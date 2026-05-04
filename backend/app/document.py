"""Plain-text extraction for office and markdown formats.

PDF + image are handled separately (pdf.py / image.py). This module covers:
  - .docx  (python-docx)
  - .pptx  (python-pptx, with slide notes)
  - .md / .markdown / .txt  (raw read, treated as plain text)
"""
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def extract_docx(path: str | Path) -> str:
    """Extract paragraphs + tables from a .docx file."""
    from docx import Document  # python-docx

    doc = Document(str(path))
    parts: list[str] = []

    # 段落順著文件順序
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    # 表格：用 ' | ' 連接 cell，' / row 分行
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append("\n".join(rows))

    full = "\n\n".join(parts).strip()
    if not full:
        raise ValueError(f"no text extracted from {Path(path).name}")
    log.info("docx: %s → %d chars", Path(path).name, len(full))
    return full


def extract_pptx(path: str | Path) -> str:
    """Extract slide text + speaker notes from a .pptx file."""
    from pptx import Presentation  # python-pptx

    prs = Presentation(str(path))
    parts: list[str] = []

    for idx, slide in enumerate(prs.slides, start=1):
        slide_lines: list[str] = [f"[Slide {idx}]"]
        # 投影片內所有 text frame
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    txt = "".join(run.text for run in para.runs).strip()
                    if txt:
                        slide_lines.append(txt)
        # 講者註解（常常包含補充重點）
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_lines.append(f"[Notes] {notes}")

        if len(slide_lines) > 1:  # 有實際內容才加
            parts.append("\n".join(slide_lines))

    full = "\n\n".join(parts).strip()
    if not full:
        raise ValueError(f"no text extracted from {Path(path).name}")
    log.info("pptx: %s → %d chars (%d slides)", Path(path).name, len(full), len(prs.slides))
    return full


def extract_text_file(path: str | Path) -> str:
    """Read raw .md / .markdown / .txt — already plain text, no parsing needed."""
    p = Path(path)
    # 嘗試常見編碼
    for enc in ("utf-8", "utf-8-sig", "gbk", "big5", "latin-1"):
        try:
            text = p.read_text(encoding=enc)
            text = text.strip()
            if not text:
                raise ValueError(f"file is empty: {p.name}")
            log.info("text: %s → %d chars (encoding=%s)", p.name, len(text), enc)
            return text
        except UnicodeDecodeError:
            continue
    raise ValueError(f"could not decode {p.name} with utf-8/gbk/big5/latin-1")
