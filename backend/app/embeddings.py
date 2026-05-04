from sentence_transformers import SentenceTransformer
from .config import settings
from .normalize import to_simplified_batch

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    # 簡繁正規化：兩邊都統一成简体，跨腳本檢索才不會被字面差異拉低相似度
    normalized = to_simplified_batch(texts)
    model = get_model()
    vectors = model.encode(normalized, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


def embed_one(text: str) -> list[float]:
    return embed([text])[0]
