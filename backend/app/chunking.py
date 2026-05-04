from .config import settings


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """
    Sliding-window character chunking. Prefers to break on paragraph/sentence
    boundaries when one exists in the trailing portion of a chunk.

    Backward-compatible: returns just the chunks. If you also need each chunk's
    starting offset in the original text (e.g. to map to a PDF page), use
    `chunk_text_with_offsets` instead.
    """
    return [c for c, _ in chunk_text_with_offsets(text, chunk_size, overlap)]


def chunk_text_with_offsets(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[tuple[str, int]]:
    """Same as chunk_text but each entry is (chunk_text, start_char_offset).

    Offsets are relative to the input string (not after .strip() of each chunk),
    so they remain accurate for later page-number mapping.
    """
    size = chunk_size or settings.chunk_size
    ov = overlap or settings.chunk_overlap
    text = text.strip()
    if not text:
        return []

    out: list[tuple[str, int]] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + size, n)
        if end < n:
            window = text[i:end]
            for sep in ("\n\n", "\n", "。", "！", "？", ". ", "! ", "? ", " "):
                idx = window.rfind(sep)
                if idx >= int(size * 0.5):
                    end = i + idx + len(sep)
                    break
        chunk = text[i:end].strip()
        if chunk:
            out.append((chunk, i))
        if end >= n:
            break
        i = max(end - ov, i + 1)
    return out
