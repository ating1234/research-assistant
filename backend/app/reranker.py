"""Cross-encoder reranker: top-N vector candidates → top-K by cross-attention score.

Model is loaded lazily on first use and cached for the process lifetime.
Gracefully falls back to vector-rank order when disabled or on load error.
"""
from .config import settings
from .normalize import to_simplified

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(settings.reranker_model)
    return _model


def rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    """Score chunks with a cross-encoder and return the top_k highest-scoring ones."""
    if not chunks:
        return []
    if not settings.reranker_enabled or len(chunks) <= top_k:
        return chunks[:top_k]
    try:
        model = _get_model()
        # 跟 embedding 一樣對齊到简体；DB 裡的 content 仍是原文，這裡只是評分用
        q_norm = to_simplified(query)
        pairs = [(q_norm, to_simplified(c["content"])) for c in chunks]
        scores = model.predict(pairs)
        ranked = sorted(zip(scores, chunks), key=lambda x: float(x[0]), reverse=True)
        return [{**c, "rerank_score": float(s)} for s, c in ranked[:top_k]]
    except Exception:
        return chunks[:top_k]
