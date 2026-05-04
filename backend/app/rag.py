import logging
import time
from collections import defaultdict
from .config import settings
from .db import db
from .embeddings import embed_one
from .normalize import to_simplified

log = logging.getLogger(__name__)

_llm_client = None


def llm_client():
    """Return a streaming-capable client.

    For groq we use the OpenAI SDK pointed at Groq's OpenAI-compatible
    endpoint. For anthropic we use the official Anthropic SDK.
    """
    global _llm_client
    if _llm_client is not None:
        return _llm_client

    if settings.llm_provider == "groq":
        from openai import OpenAI
        if not settings.groq_api_key or settings.groq_api_key.startswith("gsk_REPLACE"):
            raise RuntimeError("GROQ_API_KEY not set in .env")
        _llm_client = OpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
        )
    elif settings.llm_provider == "openai":
        from openai import OpenAI
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY not set in .env")
        _llm_client = OpenAI(
            api_key=settings.openai_api_key,
            **({"base_url": settings.openai_base_url} if settings.openai_base_url else {}),
        )
    elif settings.llm_provider == "anthropic":
        from anthropic import Anthropic
        if not settings.anthropic_api_key or settings.anthropic_api_key.startswith("sk-ant-xxx"):
            raise RuntimeError("ANTHROPIC_API_KEY not set in .env")
        _llm_client = Anthropic(api_key=settings.anthropic_api_key)
    else:
        raise RuntimeError(f"unknown LLM_PROVIDER: {settings.llm_provider}")
    return _llm_client


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid retrieval: vector ANN + BM25 keyword → Reciprocal Rank Fusion → reranker
# ─────────────────────────────────────────────────────────────────────────────

# 一個 project 的 BM25 索引快取在記憶體；當該 project 的 chunks 變動時 invalidate。
# key = project_id  → (chunks, tokenized, bm25_index)
_bm25_cache: dict[int, tuple[list[dict], list[list[str]], object]] = {}


def _invalidate_bm25_cache(project_id: int | None = None) -> None:
    """Drop cached BM25 index — call after re-chunk / new ingest / delete."""
    if project_id is None:
        _bm25_cache.clear()
    else:
        _bm25_cache.pop(project_id, None)


def _tokenize_for_bm25(text: str) -> list[str]:
    """jieba 中文分詞 + OpenCC 正規化，跟 embedding 同一條規則。"""
    import jieba
    norm = to_simplified(text)
    return [t for t in jieba.cut(norm) if t.strip()]


def _build_bm25_index(project_id: int):
    """Lazy-load all chunks of a project, tokenize, build BM25Okapi.

    For <100k chunks this is fast (a few seconds). For larger, a persistent
    index would be needed.
    """
    from rank_bm25 import BM25Okapi

    cached = _bm25_cache.get(project_id)
    if cached is not None:
        return cached

    t0 = time.time()
    with db() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.document_id, c.chunk_index, c.content, c.page_start,
                   d.filename, d.title, d.source_type, d.source_url
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.project_id = %s
            ORDER BY c.id
            """,
            (project_id,),
        ).fetchall()

    chunks = [
        {
            "id": r[0], "document_id": r[1], "chunk_index": r[2], "content": r[3],
            "page_start": r[4],
            "filename": r[5], "title": r[6], "source_type": r[7], "source_url": r[8],
        }
        for r in rows
    ]
    if not chunks:
        bm25 = None
        tokenized: list[list[str]] = []
    else:
        tokenized = [_tokenize_for_bm25(c["content"]) for c in chunks]
        bm25 = BM25Okapi(tokenized)
    log.info(
        "bm25: built index project=%d chunks=%d in %.2fs",
        project_id, len(chunks), time.time() - t0,
    )
    _bm25_cache[project_id] = (chunks, tokenized, bm25)
    return _bm25_cache[project_id]


def _bm25_topk(project_id: int, query: str, k: int) -> list[tuple[int, float]]:
    """Return [(chunk_id, bm25_score)] for top-k. Empty if KB empty."""
    chunks, _tokenized, bm25 = _build_bm25_index(project_id)
    if not bm25 or not chunks:
        return []
    q_tokens = _tokenize_for_bm25(query)
    if not q_tokens:
        return []
    scores = bm25.get_scores(q_tokens)
    # 取 top-k 的 (index, score)
    indexed = sorted(enumerate(scores), key=lambda x: -x[1])[:k]
    return [(chunks[i]["id"], float(s)) for i, s in indexed if s > 0]


def _vector_topk(project_id: int, query: str, k: int) -> list[dict]:
    """Pure vector retrieval; returns chunk dicts with `similarity`."""
    q_vec = embed_one(query)
    with db() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.document_id, c.chunk_index, c.content, c.page_start,
                   d.filename, d.title, d.source_type, d.source_url,
                   1 - (c.embedding <=> %s::vector) AS similarity
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.project_id = %s
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (q_vec, project_id, q_vec, k),
        ).fetchall()
    return [
        {
            "id": r[0], "document_id": r[1], "chunk_index": r[2], "content": r[3],
            "page_start": r[4],
            "filename": r[5], "title": r[6], "source_type": r[7], "source_url": r[8],
            "similarity": float(r[9]),
        }
        for r in rows
    ]


def _rrf_fuse(
    vector_hits: list[dict],
    bm25_hits: list[tuple[int, float]],
    k_const: int = 60,
) -> dict[int, float]:
    """Reciprocal Rank Fusion: score = Σ 1/(k_const + rank).

    Standard k=60 from Cormack et al. (2009). Lower k weights top ranks more
    aggressively; 60 is a good default that doesn't overfit.
    """
    rrf: dict[int, float] = defaultdict(float)
    for rank, hit in enumerate(vector_hits):
        rrf[hit["id"]] += 1.0 / (k_const + rank + 1)
    for rank, (cid, _score) in enumerate(bm25_hits):
        rrf[cid] += 1.0 / (k_const + rank + 1)
    return rrf


def search_chunks(query: str, *, project_id: int, top_k: int | None = None) -> list[dict]:
    """Hybrid retrieval: vector + BM25 → RRF fuse → cross-encoder rerank.

    Pipeline:
      1. Vector ANN on pgvector (gets semantic matches: synonyms, paraphrases)
      2. BM25 on jieba-tokenized text (gets exact-string matches: names, codes,
         numbers — where vectors lose to keyword precision)
      3. Reciprocal Rank Fusion combines the two rankings
      4. Cross-encoder reranker scores the fused top candidates
      5. Return top_k

    The BM25 stage is the new piece — it makes "員工編號 A0023"-style queries
    actually find the exact chunk instead of fuzzy semantically-similar ones.
    """
    from .reranker import rerank

    k = top_k or settings.top_k
    fetch_k = max(settings.reranker_fetch_k if settings.reranker_enabled else k, k)

    # 兩條路同時做，各取 fetch_k
    vector_hits = _vector_topk(project_id, query, fetch_k)
    bm25_hits = _bm25_topk(project_id, query, fetch_k)

    # RRF 融合
    rrf_scores = _rrf_fuse(vector_hits, bm25_hits)

    if not rrf_scores:
        log.info("hybrid: no candidates project=%d query=%r", project_id, query[:60])
        return []

    # 把 RRF 排序後取 top-fetch_k 候選；同時要塞回 chunk 詳細資料
    # vector_hits 已有完整 dict，BM25-only 命中要從 cache 補回來
    chunks_cache, _t, _b = _build_bm25_index(project_id)
    by_id: dict[int, dict] = {c["id"]: dict(c) for c in chunks_cache}
    # vector_hits 的 similarity 比 BM25-only 多，用 vector_hits 覆蓋
    for h in vector_hits:
        by_id[h["id"]] = dict(h)

    fused_ids = sorted(rrf_scores.keys(), key=lambda i: -rrf_scores[i])[:fetch_k]
    fused_candidates: list[dict] = []
    for cid in fused_ids:
        d = by_id.get(cid)
        if not d:
            continue
        d = dict(d)
        d["rrf_score"] = round(rrf_scores[cid], 4)
        # 沒走 vector 路徑的 chunk 沒 similarity，補 0 避免下游 KeyError
        d.setdefault("similarity", 0.0)
        fused_candidates.append(d)

    log.info(
        "hybrid: vec=%d bm25=%d fused=%d → top_k=%d",
        len(vector_hits), len(bm25_hits), len(fused_candidates), k,
    )
    return rerank(query, fused_candidates, k)


SYSTEM_PROMPT = (
    "You are a research assistant. Answer the user's question using ONLY the "
    "provided sources. Cite sources inline like [Source 1], [Source 2]. If the "
    "sources are insufficient, say so."
)


def build_user_prompt(query: str, chunks: list[dict]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, 1):
        source = c["title"] or c["filename"]
        context_parts.append(
            f"[Source {i}] {source} (chunk {c['chunk_index']})\n{c['content']}"
        )
    context = "\n\n---\n\n".join(context_parts) if context_parts else "(no relevant sources)"
    return f"=== SOURCES ===\n{context}\n\n=== QUESTION ===\n{query}"


def stream_answer(
    query: str,
    *,
    project_id: int,
    top_k: int | None = None,
    history: list[dict] | None = None,
):
    chunks = search_chunks(query, project_id=project_id, top_k=top_k)
    user_prompt = build_user_prompt(query, chunks)

    sources_payload = [
        {
            "index": i + 1,
            "document_id": c["document_id"],
            "filename": c["filename"],
            "title": c["title"],
            "source_type": c["source_type"],
            "source_url": c["source_url"],
            "chunk_index": c["chunk_index"],
            "similarity": c["similarity"],
            "preview": c["content"][:200],
        }
        for i, c in enumerate(chunks)
    ]
    yield {"type": "sources", "data": sources_payload}

    client = llm_client()

    prior = history or []
    if settings.llm_provider == "groq":
        stream = client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                *prior,
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=4096,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield {"type": "delta", "data": delta}
    else:  # anthropic
        with client.messages.stream(
            model=settings.anthropic_model,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[*prior, {"role": "user", "content": user_prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield {"type": "delta", "data": text}

    yield {"type": "done"}
