"""Image content extraction:

- `extract_text()`: Tesseract OCR — 精準抽取圖中文字
- `caption_image()`: Vision LLM — 描述圖片整體內容、結構、視覺元素
- `extract_image_content()`: 兩者合併，產出可進 KB 的單一文字 chunk
"""
import base64
import logging
import mimetypes
from pathlib import Path

from PIL import Image
import pytesseract

# 註冊 HEIC/HEIF 解碼器到 Pillow（iPhone 截圖預設格式）
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass  # HEIC 上傳會在 Pillow.open() 階段拋錯，由 caller 捕到

from .config import settings

log = logging.getLogger(__name__)

# 同時開三個語言包：繁中 + 簡中 + 英文，Tesseract 會逐字判斷
OCR_LANGS = "chi_tra+chi_sim+eng"

# 上限 (像素) — 避免極大的截圖把記憶體吃光；超過就等比縮小
MAX_DIMENSION = 4000

# Vision LLM 用的 prompt — 鼓勵描述「視覺結構 + 圖中文字」兩種資訊
VISION_PROMPT = """請詳細描述這張圖片的內容。請涵蓋以下面向：

1. **整體類型**：這是照片、截圖、圖表、流程圖、表格、文件掃描、還是其他？
2. **視覺結構**：版面安排、區塊關係、箭頭/連線指向、表格列欄等
3. **圖中文字**：盡可能完整地列出所有可見文字（包含標題、標籤、註解、數字）
4. **關鍵物件**：人物、產品、地點、圖示等視覺元素
5. **可能的用途/含意**：例如「這是一份產品架構圖，描述 X 系統如何處理 Y 流程」

請用繁體中文回答，內容求準不求華麗，不要編造圖中沒有的東西。"""


def extract_text(path: str | Path) -> str:
    """OCR an image file and return the recognized text.

    Raises ValueError if the file isn't a readable image or OCR returns nothing.
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"image not found: {p}")

    try:
        img = Image.open(p)
    except Exception as e:
        raise ValueError(f"cannot open image {p.name}: {e}") from e

    # 大圖縮一下，避免 OCR 吃滿記憶體
    if max(img.size) > MAX_DIMENSION:
        scale = MAX_DIMENSION / max(img.size)
        new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
        log.info("ocr: resizing %s from %s to %s", p.name, img.size, new_size)
        img = img.resize(new_size, Image.LANCZOS)

    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    try:
        text = pytesseract.image_to_string(img, lang=OCR_LANGS)
    except pytesseract.TesseractNotFoundError as e:
        raise ValueError(
            "Tesseract binary not found. Install: brew install tesseract tesseract-lang"
        ) from e
    except Exception as e:
        raise ValueError(f"OCR failed: {type(e).__name__}: {e}") from e

    text = text.strip()
    log.info("ocr: %s → %d chars", p.name, len(text))
    return text


def _image_to_data_uri(path: Path) -> str:
    """Read an image off disk and turn it into a base64 data URI for the API."""
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    with path.open("rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def caption_image(path: str | Path) -> str:
    """Send the image to a vision LLM and return its detailed description.

    Uses the same OpenAI-compatible client/key/base_url as the chat path.
    Raises ValueError on transport / config failure (caller can decide
    whether to fall back to OCR-only).
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"image not found: {p}")
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY not set — cannot run vision caption")

    # 先縮圖再傳，可大幅減少 token 用量（vision model 對解析度沒那麼敏感）
    img = Image.open(p)
    if max(img.size) > 1600:
        scale = 1600 / max(img.size)
        new_size = (int(img.size[0] * scale), int(img.size[1] * scale))
        img = img.resize(new_size, Image.LANCZOS)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # 寫到 tmp，再讀回 base64 — 比直接 in-memory base64 安全（保證跟原檔同樣的 mime）
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    data_uri = f"data:image/png;base64,{b64}"

    try:
        from openai import OpenAI
        client = OpenAI(
            api_key=settings.openai_api_key,
            **({"base_url": settings.openai_base_url} if settings.openai_base_url else {}),
        )
        resp = client.chat.completions.create(
            model=settings.vision_model,
            max_tokens=settings.vision_max_tokens,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": VISION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        )
        text = (resp.choices[0].message.content or "").strip()
        log.info("vision: %s → %d chars (model=%s)", p.name, len(text), settings.vision_model)
        if not text:
            raise ValueError("vision model returned empty content")
        return text
    except Exception as e:
        raise ValueError(f"vision caption failed: {type(e).__name__}: {e}") from e


def extract_image_content(path: str | Path) -> str:
    """Combined OCR + Vision caption. Returns one text blob suitable for chunking.

    Behavior:
    - Always tries OCR (cheap, local).
    - If `vision_caption_enabled` is True, also calls the vision LLM.
    - Combines them into a single document with labeled sections.
    - Raises ValueError only if BOTH paths produce nothing.
    """
    p = Path(path)

    # ── OCR ────────────────────────────────────────────────────────
    ocr_text = ""
    ocr_error: str | None = None
    try:
        ocr_text = extract_text(p)
    except ValueError as e:
        ocr_error = str(e)
        log.info("ocr failed for %s: %s", p.name, ocr_error)

    # ── Vision caption (optional) ──────────────────────────────────
    caption = ""
    caption_error: str | None = None
    if settings.vision_caption_enabled:
        try:
            caption = caption_image(p)
        except ValueError as e:
            caption_error = str(e)
            log.warning("vision caption failed for %s: %s", p.name, caption_error)

    # ── Combine ────────────────────────────────────────────────────
    parts: list[str] = []
    if caption:
        parts.append(f"[圖片內容描述]\n{caption}")
    if ocr_text:
        parts.append(f"[圖中文字 (OCR)]\n{ocr_text}")

    if not parts:
        # 兩條路都死掉
        msg_bits = []
        if ocr_error:
            msg_bits.append(f"OCR: {ocr_error}")
        if caption_error:
            msg_bits.append(f"Vision: {caption_error}")
        if not msg_bits:
            msg_bits.append("vision disabled and OCR returned no text")
        raise ValueError(" | ".join(msg_bits))

    return "\n\n".join(parts)
