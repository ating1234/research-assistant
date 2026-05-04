"""Tool definitions and implementations for the agent.

Tools are exposed to the LLM in OpenAI function-calling format. Each tool
implementation returns a dict that's both fed back to the LLM (as a stringified
JSON tool result) and emitted as a `tool_result` SSE event for the UI.
"""
import json
from .config import settings
from .db import db
from .rag import search_chunks
from .web import fetch_and_extract, FetchError

# OpenAI/Groq function-calling spec
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the user's personal knowledge base of indexed PDFs and web pages "
                "using semantic vector similarity. Use this FIRST when the question may be "
                "covered by documents the user has saved. Returns the top matching text "
                "chunks with their source citations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The semantic search query. Rephrase the user's question into focused search terms.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "How many chunks to retrieve. Default 5, max 10.",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": (
                "Search the live web for current information. Use this when the question "
                "is about recent events, current data, or topics unlikely to be in the "
                "user's knowledge base. Returns a list of result URLs with titles and "
                "snippets — call fetch_url on the most relevant one to get full content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The web search query.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "How many results to return. Default 5.",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": (
                "Fetch and extract the main content of a specific web page. Use after "
                "search_web returns a promising URL to read the full article."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The full http(s) URL to fetch."}
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_images",
            "description": (
                "Search the user's KB for an IMAGE (screenshot, diagram, slide, photo) "
                "matching the query. Hybrid: CLIP visual similarity + OCR/Vision-LLM text. "
                "Returns AT MOST 1 result — only when the match is confident enough.\n"
                "Use when:\n"
                "- User explicitly asks about an image / 圖 / 截圖 / 圖表 / diagram / chart / slide\n"
                "- A search_knowledge_base hit was a `source_type=image` doc and the user "
                "wants to see/reference the actual visual\n"
                "- User asks 'show me the X' or '哪張圖...'\n"
                "Do NOT call for plain factual questions answerable from text. Empty result "
                "means no image matches well — just answer from text instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Description of the image to find (in user's language).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_kb_document",
            "description": (
                "Fetch the FULL content of a single knowledge-base document by ID — every "
                "chunk concatenated in order. Use this AFTER search_knowledge_base when:\n"
                "- All retrieved chunks come from the SAME document but lack a specific "
                "entity / name / section the user asked about (the answer is likely in "
                "OTHER chunks of the same document).\n"
                "- The user references a specific portion (e.g. '後段', '結論', a named "
                "subsection) that the initial search may have missed.\n"
                "- A vector search is unlikely to find a passage that uses different "
                "vocabulary than the user's query.\n"
                "Returns the document's title, source, and every chunk in chunk_index "
                "order. Prefer this over running 3+ different KB searches on the same doc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "integer",
                        "description": (
                            "The `document_id` field from a prior search_knowledge_base "
                            "result. NEVER invent this number — only use IDs you've actually "
                            "seen returned in a search_knowledge_base response."
                        ),
                    },
                },
                "required": ["document_id"],
            },
        },
    },
]


# ---------- implementations ----------

def _tool_search_knowledge_base(query: str, top_k: int = 5, *, project_id: int) -> dict:
    top_k = max(1, min(int(top_k or 5), 10))
    chunks = search_chunks(query, project_id=project_id, top_k=top_k)
    results = []
    for c in chunks:
        item = {
            "title": c["title"] or c["filename"],
            "source_type": c["source_type"],
            "source_url": c["source_url"],
            "chunk_index": c["chunk_index"],
            "similarity": round(c["similarity"], 3),
            "content": c["content"],
            "document_id": c["document_id"],  # exposed to LLM so it can call fetch_kb_document
            "chunk_id": c["id"],              # for jump-to-source UI
            "page_start": c.get("page_start"),
        }
        if "rerank_score" in c:
            item["rerank_score"] = round(c["rerank_score"], 3)
        results.append(item)
    return {"query": query, "results": results}


def _tool_search_web(query: str, max_results: int = 5) -> dict:
    if not settings.tavily_api_key or settings.tavily_api_key.startswith("tvly_REPLACE"):
        return {"error": "TAVILY_API_KEY not set in .env"}
    from tavily import TavilyClient

    client = TavilyClient(api_key=settings.tavily_api_key)
    max_results = max(1, min(int(max_results or 5), 10))
    try:
        resp = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
            include_answer=False,
        )
    except Exception as e:
        return {"error": f"tavily error: {type(e).__name__}: {e}"}

    return {
        "query": query,
        "results": [
            {
                "title": r.get("title"),
                "url": r.get("url"),
                "snippet": r.get("content", "")[:500],
                "score": r.get("score"),
            }
            for r in resp.get("results", [])
        ],
    }


def _tool_fetch_url(url: str) -> dict:
    try:
        text, title = fetch_and_extract(url)
    except FetchError as e:
        return {"error": str(e), "url": url}
    # cap at ~6k chars to control context size
    truncated = text[:6000]
    return {
        "url": url,
        "title": title,
        "content": truncated,
        "truncated": len(text) > 6000,
        "full_length": len(text),
    }


# 餵給 LLM 時的內容上限：完整文件可能很長（影像 OCR/Vision 的圖檔尤其）
# 8000 字大約 4000-6000 token，給 GPT-5.4 仍綽綽有餘
_FETCH_DOC_MAX_CHARS = 8000


def _tool_fetch_kb_document(document_id: int) -> dict:
    """Pull every chunk of a KB document, in chunk_index order."""
    try:
        doc_id_int = int(document_id)
    except (TypeError, ValueError):
        return {"error": f"document_id must be an integer, got {document_id!r}"}

    with db() as conn:
        rows = conn.execute(
            """
            SELECT d.title, d.filename, d.source_type, d.source_url,
                   c.chunk_index, c.content
            FROM documents d
            JOIN chunks c ON c.document_id = d.id
            WHERE d.id = %s
            ORDER BY c.chunk_index ASC
            """,
            (doc_id_int,),
        ).fetchall()
    if not rows:
        return {"error": f"document_id {doc_id_int} not found in knowledge base"}

    title = rows[0][0] or rows[0][1]
    full_text = "\n\n".join(r[5] for r in rows)
    truncated = len(full_text) > _FETCH_DOC_MAX_CHARS
    return {
        "document_id": doc_id_int,
        "title": title,
        "source_type": rows[0][2],
        "source_url": rows[0][3],
        "chunk_count": len(rows),
        "content": full_text[:_FETCH_DOC_MAX_CHARS],
        "truncated": truncated,
        "full_length": len(full_text),
    }


def _tool_search_images(query: str, *, project_id: int) -> dict:
    """Top-1 + threshold variant for the agent. Returns image metadata or empty.

    The threshold filters out "I had to return SOMETHING" cases where nothing
    actually matches well — e.g. user asked about food, KB has only meeting
    screenshots → empty result, agent answers without an image.
    """
    # Lazy import to avoid main.py ↔ tools.py circular at module load
    from .main import _hybrid_image_search

    # RRF score lower bound. Empirically:
    #   ~0.0325  → strong match (top of both ranks)
    #   ~0.020+  → at least one side strongly hit
    #   ~0.016   → only one side, low rank ("餐廳食物" miss-style)
    THRESHOLD = 0.022

    hits = _hybrid_image_search(query, project_id=project_id, top_k=3)
    if not hits:
        return {"query": query, "result": None, "reason": "no images in KB"}
    best = hits[0]
    if best["rrf_score"] < THRESHOLD:
        return {
            "query": query, "result": None,
            "reason": f"best match too weak (rrf={best['rrf_score']:.4f} < {THRESHOLD})",
        }
    return {
        "query": query,
        "result": {
            "document_id": best["id"],
            "label": best["label"],
            "filename": best["filename"],
            "summary": best.get("summary"),
            "snippet": best.get("snippet"),
            "rrf_score": best["rrf_score"],
            "clip_similarity": best.get("similarity"),
            "text_score": best.get("text_score"),
        },
    }


_DISPATCH = {
    "search_knowledge_base": _tool_search_knowledge_base,
    "search_web": _tool_search_web,
    "fetch_url": _tool_fetch_url,
    "fetch_kb_document": _tool_fetch_kb_document,
    "search_images": _tool_search_images,
}


def execute_tool(name: str, args: dict, *, project_id: int) -> dict:
    """Run a tool by name with parsed args. Returns a dict (the result payload)."""
    fn = _DISPATCH.get(name)
    if fn is None:
        return {"error": f"unknown tool: {name}"}
    try:
        if name in ("search_knowledge_base", "search_images"):
            return fn(**args, project_id=project_id)
        return fn(**args)
    except TypeError as e:
        return {"error": f"bad args for {name}: {e}"}
    except Exception as e:
        return {"error": f"{name} failed: {type(e).__name__}: {e}"}


def serialize_for_llm(name: str, result: dict) -> str:
    """Compact JSON for feeding back to the LLM as tool_result content."""
    # strip internal fields (prefixed _) before sending to the model
    if "results" in result and isinstance(result["results"], list):
        clean_results = [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in result["results"]
        ]
        slim = {**result, "results": clean_results}
    else:
        slim = result
    return json.dumps(slim, ensure_ascii=False)
