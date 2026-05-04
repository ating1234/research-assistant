"""Audio transcription via Whisper + YouTube/podcast download via yt-dlp.

Pipeline:
  - file upload (.mp3/.m4a/...)  → transcribe → text → existing index pipeline
  - YouTube URL                  → yt-dlp download (.m4a) → transcribe → index

Whisper backend: mlx-whisper, optimized for Apple Silicon (~5x faster than
PyTorch CPU). Model is auto-downloaded from Hugging Face on first use.
"""
import logging
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from .config import settings

log = logging.getLogger(__name__)


# 初次呼叫時 mlx-whisper 會去 HF 下載模型 (~150MB for base). 之後快取在
# ~/.cache/huggingface/. 後續呼叫只需 0 秒載入時間。
_MLX_MODEL_NAME_MAP = {
    "tiny":   "mlx-community/whisper-tiny-mlx",
    "base":   "mlx-community/whisper-base-mlx",
    "small":  "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large":  "mlx-community/whisper-large-v3-mlx",
}

# YouTube / 影音平台 host 白名單。yt-dlp 支援上千網站；放寬太多會
# 變成繞 SSRF 的後門。先列常用幾個，要加就加。
ALLOWED_YT_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
    "music.youtube.com",
    "www.bilibili.com", "bilibili.com",
    "vimeo.com", "www.vimeo.com",
    "soundcloud.com", "www.soundcloud.com",
    "podcasts.apple.com", "open.spotify.com",  # spotify 通常需登入會失敗，留著當提示
}


def is_audio_video_url(url: str) -> bool:
    """Heuristic: should this URL go through the audio download path?"""
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return host in ALLOWED_YT_HOSTS


def _whisper_model_id() -> str:
    raw = (settings.whisper_model or "base").strip()
    return _MLX_MODEL_NAME_MAP.get(raw, raw)  # 允許直接傳完整 HF id


def transcribe_audio(path: str | Path) -> str:
    """Transcribe an audio file to plain text.

    Auto-detects language by default; respects `settings.whisper_language`
    when set (e.g. "zh", "en", "ja").
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"audio file not found: {p}")

    import mlx_whisper  # imports lazily — heavy

    model_id = _whisper_model_id()
    kwargs: dict = {"path_or_hf_repo": model_id}
    if settings.whisper_language:
        kwargs["language"] = settings.whisper_language

    t0 = time.time()
    try:
        result = mlx_whisper.transcribe(str(p), **kwargs)
    except Exception as e:
        raise ValueError(f"whisper transcription failed: {type(e).__name__}: {e}") from e

    text = (result.get("text") or "").strip()
    if not text:
        raise ValueError("whisper returned empty transcription (audio may be silent)")
    log.info(
        "whisper: %s → %d chars in %.1fs (model=%s, lang=%s)",
        p.name, len(text), time.time() - t0, model_id,
        result.get("language") or "auto",
    )
    return text


def download_audio(url: str, dest_dir: Path) -> tuple[Path, str | None]:
    """Download audio from a YouTube/podcast URL via yt-dlp.

    Returns (saved_path, video_title). Saves as .m4a into `dest_dir` with a
    UUID-prefixed filename. Raises ValueError on bad URL / yt-dlp failure.
    """
    if not is_audio_video_url(url):
        raise ValueError(
            f"URL host not on allowed audio/video list. Allowed: "
            + ", ".join(sorted(ALLOWED_YT_HOSTS))
        )
    if not shutil.which("yt-dlp"):
        # python-side import for the case it's installed via pip but not on PATH
        try:
            import yt_dlp  # noqa: F401
        except ImportError:
            raise ValueError("yt-dlp not installed — run: pip install yt-dlp")

    dest_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(dest_dir / f"{uuid.uuid4().hex[:8]}_yt_%(id)s.%(ext)s")

    # Use the python API rather than subprocess for richer error info
    import yt_dlp

    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "m4a",
            "preferredquality": "128",
        }],
    }
    t0 = time.time()
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            # download path after post-processing
            saved = Path(ydl.prepare_filename(info))
            # post-processor turns .webm/.mp4 → .m4a, fix extension
            if saved.suffix != ".m4a":
                m4a = saved.with_suffix(".m4a")
                if m4a.exists():
                    saved = m4a
            title = info.get("title") or info.get("id")
    except yt_dlp.utils.DownloadError as e:
        raise ValueError(f"yt-dlp download failed: {e}") from e
    except Exception as e:
        raise ValueError(f"yt-dlp error: {type(e).__name__}: {e}") from e

    if not saved.exists():
        raise ValueError(f"yt-dlp finished but file not found: {saved}")
    log.info("yt-dlp: %s → %s (%.1fMB in %.1fs)",
             url, saved.name, saved.stat().st_size / 1024 / 1024, time.time() - t0)
    return saved, title


def extract_audio_content(path: str | Path) -> str:
    """One-stop: transcribe an audio file and return text for indexing."""
    return transcribe_audio(path)
