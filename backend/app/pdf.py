"""PDF text extraction.

Primary: pdfplumber — better than pypdf for layout, tables, and complex PDFs.
Fallback: pypdf — lighter, kicks in if pdfplumber returns nothing (rare).

Returns BOTH the concatenated text and a `page_map` (list of cumulative
char-offsets where each page ends) so callers can later locate any chunk's
source page — useful for "click citation → jump to page" UX.
"""
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def extract_text_with_pages(path: str | Path) -> tuple[str, list[int]]:
    """Return (full_text, page_end_offsets).

    `page_end_offsets[i]` = total char-count after page (i+1) is appended.
    To find the page for any character offset `pos`:
        page_index = bisect_left(page_end_offsets, pos)
        page_number = page_index + 1   # human-friendly 1-based
    """
    p = Path(path)
    parts: list[str] = []
    page_ends: list[int] = []
    running = 0

    # ── primary: pdfplumber ────────────────────────────────────────
    try:
        import pdfplumber
        with pdfplumber.open(str(p)) as pdf:
            for page in pdf.pages:
                page_text = (page.extract_text() or "").strip()
                # 表格：用 markdown-ish 渲染補在文字後面（pdfplumber 抽 text
                # 對表格只抓字面、結構容易亂；單獨 extract_tables 結構乾淨）
                rendered_tables: list[str] = []
                for table in page.extract_tables() or []:
                    rendered = _render_table(table)
                    if rendered:
                        rendered_tables.append(rendered)

                segments = []
                if page_text:
                    segments.append(page_text)
                if rendered_tables:
                    segments.append("\n\n".join(rendered_tables))

                if segments:
                    chunk = "\n\n".join(segments)
                    parts.append(chunk)
                    running += len(chunk) + 2  # "\n\n" 接下一頁
                page_ends.append(running)
        full = "\n\n".join(parts).strip()
        if full:
            log.info("pdf: pdfplumber → %d pages, %d chars", len(page_ends), len(full))
            return full, page_ends
    except Exception as e:
        log.warning("pdf: pdfplumber failed (%s) — falling back to pypdf", e)

    # ── fallback: pypdf ────────────────────────────────────────────
    from pypdf import PdfReader
    reader = PdfReader(str(p))
    parts = []
    page_ends = []
    running = 0
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            parts.append(txt)
            running += len(txt) + 2
        page_ends.append(running)
    full = "\n\n".join(parts).strip()
    log.info("pdf: pypdf fallback → %d pages, %d chars", len(page_ends), len(full))
    return full, page_ends


def extract_text(path: str | Path) -> str:
    """Backward-compatible: return only the text body."""
    text, _ = extract_text_with_pages(path)
    return text


def _render_table(table: list[list[str | None]]) -> str:
    """Render a 2D table as plain pipe-delimited rows. Skips empty rows."""
    rows: list[str] = []
    for row in table:
        cells = [(c or "").strip() for c in row]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)
