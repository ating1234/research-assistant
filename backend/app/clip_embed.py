"""Multimodal embedding via Jina-CLIP-v1.

Same vector space for text and images (768-dim). Use cases:
  - Encode an uploaded image → store on documents.image_embedding
  - Encode a text query → search images by cosine similarity

Model is lazy-loaded on first use (~600MB download first time, then cached).
"""
import logging
from pathlib import Path

log = logging.getLogger(__name__)

_clip_model = None

# Jina-CLIP-v1 outputs 768-dim vectors (matches schema VECTOR(768))
CLIP_DIM = 768


def _model():
    global _clip_model
    if _clip_model is None:
        import time
        from sentence_transformers import SentenceTransformer
        t0 = time.time()
        _clip_model = SentenceTransformer("jinaai/jina-clip-v1", trust_remote_code=True)
        log.info("clip: loaded jina-clip-v1 in %.1fs", time.time() - t0)
    return _clip_model


def embed_image(path: str | Path) -> list[float]:
    """Encode an image file to a 768-dim vector. Raises ValueError on failure."""
    from PIL import Image
    p = Path(path)
    if not p.exists():
        raise ValueError(f"image not found: {p}")
    try:
        img = Image.open(p)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
    except Exception as e:
        raise ValueError(f"cannot open image: {e}") from e
    vec = _model().encode(img, convert_to_numpy=True)
    return vec.tolist()


def embed_text(text: str) -> list[float]:
    """Encode a text query to a 768-dim vector in the same space as images."""
    if not text:
        raise ValueError("text is empty")
    vec = _model().encode(text, convert_to_numpy=True)
    return vec.tolist()
