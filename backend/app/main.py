import json
import logging
import re
import uuid
from pathlib import Path, PurePosixPath
from fastapi import FastAPI, UploadFile, File, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

# Configure once at import time so all submodule loggers inherit
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("app.main")

from .db import db, init_schema
from .pdf import extract_text, extract_text_with_pages
from .image import extract_image_content
from .document import extract_docx, extract_pptx, extract_text_file
from .audio import extract_audio_content, download_audio, is_audio_video_url
from .web import fetch_and_extract, FetchError, probe as web_probe
from .chunking import chunk_text
from .embeddings import embed
from .config import settings
from .rag import stream_answer
from .agent import run_agent
from . import conversation

app = FastAPI(title="Personal Research Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


@app.on_event("startup")
def _startup():
    init_schema()
    log.info("startup: schema ready, llm_provider=%s", settings.llm_provider)


# ---------- helpers ----------

# Disallow control chars + filesystem-significant chars. Chinese / spaces are fine.
_UNSAFE_CHARS_RE = re.compile(r'[\x00-\x1f/\\:*?"<>|]')


# 允許上傳的副檔名 → source_type 對照表
ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    # 圖片
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".bmp": "image",
    ".tif": "image",
    ".tiff": "image",
    ".heic": "image",
    ".heif": "image",
    # Office
    ".docx": "docx",
    ".pptx": "pptx",
    # 純文字
    ".md": "text",
    ".markdown": "text",
    ".txt": "text",
    # 音訊（Whisper 轉錄 → 文字）
    ".mp3": "audio",
    ".m4a": "audio",
    ".wav": "audio",
    ".flac": "audio",
    ".ogg": "audio",
    ".opus": "audio",
    ".webm": "audio",  # YouTube downloader 常輸出
}


def _classify_filename(name: str | None) -> str | None:
    """Return source_type ('pdf' | 'image') if filename is supported, else None."""
    if not name:
        return None
    lower = name.lower()
    for ext, kind in ALLOWED_EXTENSIONS.items():
        if lower.endswith(ext):
            return kind
    return None


def _safe_stored_filename(raw: str | None) -> str:
    """Build a safe on-disk filename: random prefix + sanitized basename.

    Strips any path components and dangerous characters so a malicious
    `../../etc/passwd.pdf` cannot escape `UPLOAD_DIR`. The random prefix
    prevents collisions when two users upload the same filename.

    Caller has already validated the extension via `_classify_filename`,
    so we just preserve whatever extension came in.
    """
    raw = (raw or "").strip()
    # strip path components from both POSIX and Windows-style paths
    basename = PurePosixPath(raw.replace("\\", "/")).name
    safe = _UNSAFE_CHARS_RE.sub("_", basename).strip(". ")
    if not safe or safe in (".", ".."):
        safe = "unnamed"
    return f"{uuid.uuid4().hex[:8]}_{safe}"


def _resolve_in_upload_dir(filename: str) -> Path:
    """Return the absolute path inside UPLOAD_DIR; raise if it escapes."""
    candidate = (UPLOAD_DIR / filename).resolve()
    upload_root = UPLOAD_DIR.resolve()
    if not candidate.is_relative_to(upload_root):
        raise HTTPException(400, f"invalid filename: {filename!r}")
    return candidate


def _ensure_project_exists(project_id: int) -> None:
    with db() as conn:
        row = conn.execute("SELECT 1 FROM projects WHERE id = %s", (project_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"project {project_id} not found")


def _index_document(
    text: str,
    *,
    project_id: int,
    filename: str,
    title: str | None,
    source_type: str,
    source_url: str | None,
    page_map: list[int] | None = None,
    content_hash: str | None = None,
) -> tuple[int, int]:
    """Chunk + embed + insert. Returns (document_id, chunk_count).

    `page_map` (optional, PDF only): list of cumulative end-offsets per page,
    used to attach a `page_start` page-number to each chunk for citation
    jump-to-page UX. None for non-PDF formats.
    """
    from .chunking import chunk_text_with_offsets
    pairs = chunk_text_with_offsets(text)
    if not pairs:
        raise HTTPException(400, "no extractable text after chunking")

    chunks = [c for c, _ in pairs]
    vectors = embed(chunks)

    # 把每個 chunk 的起始 char offset 換算成 PDF 頁碼（其它格式 None）
    page_starts: list[int | None] = [None] * len(pairs)
    if page_map:
        from bisect import bisect_left
        for idx, (_, offset) in enumerate(pairs):
            # bisect_left: 找出第一個 >= offset 的 page_end
            page_idx = bisect_left(page_map, offset)
            if page_idx < len(page_map):
                page_starts[idx] = page_idx + 1  # 人讀的 1-based 頁碼

    with db() as conn:
        doc_id = conn.execute(
            """
            INSERT INTO documents
                (filename, title, source_type, source_url, project_id, chunk_size, chunk_overlap, content_hash)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id
            """,
            (filename, title, source_type, source_url, project_id,
             settings.chunk_size, settings.chunk_overlap, content_hash),
        ).fetchone()[0]
        with conn.cursor() as cur:
            for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
                cur.execute(
                    "INSERT INTO chunks (document_id, chunk_index, content, embedding, page_start) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    (doc_id, idx, chunk, vec, page_starts[idx]),
                )
    # 新文件加進來 → 該 project 的 BM25 索引要重建
    from .rag import _invalidate_bm25_cache
    _invalidate_bm25_cache(project_id)

    # ── 自動摘要（Tier 3）— 失敗不影響主流程 ──────────────────────
    try:
        from .summary import summarize_document
        summary = summarize_document(text)
        if summary:
            with db() as conn:
                conn.execute(
                    "UPDATE documents SET summary = %s, summary_at = NOW() WHERE id = %s",
                    (summary, doc_id),
                )
    except Exception as e:
        log.warning("summary skipped doc=%s: %s", doc_id, e)

    return doc_id, len(chunks)


def _maybe_attach_image_embedding(doc_id: int, source_type: str, file_on_disk: Path | None) -> None:
    """For source_type='image', compute Jina-CLIP image embedding & store on doc."""
    if source_type != "image" or file_on_disk is None or not file_on_disk.exists():
        return
    try:
        from .clip_embed import embed_image
        vec = embed_image(file_on_disk)
        with db() as conn:
            conn.execute(
                "UPDATE documents SET image_embedding = %s WHERE id = %s",
                (vec, doc_id),
            )
        log.info("clip: attached image_embedding to doc=%s", doc_id)
    except Exception as e:
        log.warning("clip: skipped doc=%s: %s", doc_id, e)


# ---------- request models ----------

class QueryRequest(BaseModel):
    query: str
    project_id: int
    top_k: int | None = None
    mode: str | None = None  # "agent" (default) | "rag"
    conversation_id: str | None = None


class IngestUrlRequest(BaseModel):
    url: str
    project_id: int


class ProjectCreateRequest(BaseModel):
    name: str
    description: str | None = None


class ProjectUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None


# ---------- health ----------

@app.get("/api/health")
def health():
    return {"ok": True}


# ---------- projects ----------

@app.get("/api/projects")
def list_projects():
    with db() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.description, p.created_at,
                   COUNT(DISTINCT d.id) AS doc_count,
                   COUNT(c.id) AS chunk_count
            FROM projects p
            LEFT JOIN documents d ON d.project_id = p.id
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY p.id
            ORDER BY p.id
            """
        ).fetchall()
    return [
        {
            "id": r[0],
            "name": r[1],
            "description": r[2],
            "created_at": r[3].isoformat(),
            "doc_count": r[4],
            "chunk_count": r[5],
        }
        for r in rows
    ]


@app.post("/api/projects")
def create_project(req: ProjectCreateRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "name is required")
    with db() as conn:
        try:
            row = conn.execute(
                "INSERT INTO projects (name, description) VALUES (%s, %s) RETURNING id, name, description, created_at",
                (name, req.description),
            ).fetchone()
        except Exception as e:
            raise HTTPException(409, f"project name conflict: {e}")
    return {
        "id": row[0],
        "name": row[1],
        "description": row[2],
        "created_at": row[3].isoformat(),
        "doc_count": 0,
        "chunk_count": 0,
    }


@app.patch("/api/projects/{project_id}")
def update_project(project_id: int, req: ProjectUpdateRequest):
    fields = []
    params: list = []
    if req.name is not None:
        fields.append("name = %s")
        params.append(req.name.strip())
    if req.description is not None:
        fields.append("description = %s")
        params.append(req.description)
    if not fields:
        raise HTTPException(400, "nothing to update")
    params.append(project_id)
    with db() as conn:
        cur = conn.execute(
            f"UPDATE projects SET {', '.join(fields)} WHERE id = %s",
            tuple(params),
        )
        if cur.rowcount == 0:
            raise HTTPException(404, "project not found")
    return {"ok": True}


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: int):
    with db() as conn:
        # prevent deleting the last project
        count = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        if count <= 1:
            raise HTTPException(400, "cannot delete the last project")
        cur = conn.execute("DELETE FROM projects WHERE id = %s", (project_id,))
        if cur.rowcount == 0:
            raise HTTPException(404, "project not found")
    return {"ok": True}


# ---------- documents ----------

@app.get("/api/documents")
def list_documents(project_id: int = Query(..., description="filter by project")):
    with db() as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.title, d.source_type, d.source_url, d.created_at,
                   d.summary,
                   COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            WHERE d.project_id = %s
            GROUP BY d.id
            ORDER BY d.created_at DESC
            """,
            (project_id,),
        ).fetchall()
    return [
        {
            "id": r[0],
            "filename": r[1],
            "title": r[2],
            "source_type": r[3],
            "source_url": r[4],
            "created_at": r[5].isoformat(),
            "summary": r[6],
            "chunk_count": r[7],
        }
        for r in rows
    ]


class SummarizeRequest(BaseModel):
    document_id: int


@app.post("/api/documents/{doc_id}/summarize")
def regenerate_summary(doc_id: int):
    """Force re-generate summary for an existing document.

    Used to backfill summaries for older documents that were ingested before
    Tier 3, or to refresh stale summaries after a major rechunk.
    """
    with db() as conn:
        row = conn.execute(
            "SELECT title, filename FROM documents WHERE id = %s",
            (doc_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "document not found")
        # Reconstruct text from chunks (preserves whatever extraction we did)
        chunk_rows = conn.execute(
            "SELECT content FROM chunks WHERE document_id = %s ORDER BY chunk_index",
            (doc_id,),
        ).fetchall()
    if not chunk_rows:
        raise HTTPException(400, "no chunks to summarize from")

    full_text = "\n\n".join(r[0] for r in chunk_rows)
    from .summary import summarize_document
    summary = summarize_document(full_text)
    if not summary:
        raise HTTPException(500, "summarization failed (LLM unavailable or text too short)")
    with db() as conn:
        conn.execute(
            "UPDATE documents SET summary = %s, summary_at = NOW() WHERE id = %s",
            (summary, doc_id),
        )
    return {"ok": True, "summary": summary}


@app.get("/api/documents/{doc_id}/chunks")
def list_chunks(doc_id: int):
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, chunk_index, content, LENGTH(content) AS char_count, page_start
            FROM chunks
            WHERE document_id = %s
            ORDER BY chunk_index
            """,
            (doc_id,),
        ).fetchall()
    return [
        {
            "id": r[0],
            "chunk_index": r[1],
            "content": r[2],
            "char_count": r[3],
            "page_start": r[4],
        }
        for r in rows
    ]


@app.get("/api/chunks/{chunk_id}/context")
def get_chunk_with_context(chunk_id: int, neighbors: int = 1):
    """Return a chunk plus N neighbors before & after, for the citation modal.

    Includes parent-document metadata (title, filename, source_url, source_type)
    so the UI can render a header and an "open original" link.
    """
    neighbors = max(0, min(int(neighbors), 5))
    with db() as conn:
        # Anchor chunk + parent doc
        anchor = conn.execute(
            """
            SELECT c.id, c.document_id, c.chunk_index, c.content, c.page_start,
                   d.title, d.filename, d.source_type, d.source_url, d.project_id
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.id = %s
            """,
            (chunk_id,),
        ).fetchone()
        if not anchor:
            raise HTTPException(404, "chunk not found")
        (anchor_id, doc_id, anchor_idx, anchor_content, anchor_page,
         d_title, d_filename, d_type, d_url, _) = anchor

        # Pull a window of [anchor_idx - n, anchor_idx + n]
        rows = conn.execute(
            """
            SELECT id, chunk_index, content, page_start
            FROM chunks
            WHERE document_id = %s AND chunk_index BETWEEN %s AND %s
            ORDER BY chunk_index
            """,
            (doc_id, anchor_idx - neighbors, anchor_idx + neighbors),
        ).fetchall()

        # Also report total chunk count so UI can show "5 / 23"
        total = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = %s",
            (doc_id,),
        ).fetchone()[0]

    return {
        "document": {
            "id": doc_id,
            "title": d_title,
            "filename": d_filename,
            "source_type": d_type,
            "source_url": d_url,
            "chunk_count": total,
        },
        "anchor_chunk_id": anchor_id,
        "anchor_chunk_index": anchor_idx,
        "anchor_page_start": anchor_page,
        "chunks": [
            {"id": r[0], "chunk_index": r[1], "content": r[2], "page_start": r[3]}
            for r in rows
        ],
    }


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    with db() as conn:
        # 先撈 project_id 等下要 invalidate BM25 cache
        row = conn.execute("SELECT project_id FROM documents WHERE id = %s", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(404, "document not found")
        proj = row[0]
        conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
    from .rag import _invalidate_bm25_cache
    _invalidate_bm25_cache(proj)
    return {"ok": True}


@app.post("/api/documents/upload")
async def upload_files(
    files: list[UploadFile] = File(...),
    project_id: int = Form(...),
):
    """Upload PDFs or images. Images go through Tesseract OCR before indexing."""
    _ensure_project_exists(project_id)

    max_bytes = settings.max_pdf_mb * 1024 * 1024
    chunk_bytes = 64 * 1024  # 64 KB per read

    results: list[dict] = []
    for file in files:
        original = file.filename or "(unnamed)"
        kind = _classify_filename(file.filename)
        if kind is None:
            allowed = ", ".join(sorted(ALLOWED_EXTENSIONS.keys()))
            results.append({
                "filename": original,
                "ok": False,
                "error": f"unsupported file type — allowed: {allowed}",
            })
            continue

        stored_name = _safe_stored_filename(file.filename)
        dest = _resolve_in_upload_dir(stored_name)
        too_large = False
        try:
            # ── Streaming write with size cap + 同步算 SHA-256 重複偵測 ────
            import hashlib
            hasher = hashlib.sha256()
            total = 0
            with dest.open("wb") as out:
                while True:
                    chunk = await file.read(chunk_bytes)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        too_large = True
                        break
                    out.write(chunk)
                    hasher.update(chunk)
            if too_large:
                dest.unlink(missing_ok=True)
                results.append({
                    "filename": original,
                    "ok": False,
                    "error": f"file too large (> {settings.max_pdf_mb} MB)",
                })
                continue

            content_hash = hasher.hexdigest()

            # ── 重複檔偵測 ────────────────────────────────────────────────
            with db() as conn:
                dup = conn.execute(
                    """
                    SELECT id, COALESCE(title, filename) AS label
                    FROM documents
                    WHERE project_id = %s AND content_hash = %s
                    LIMIT 1
                    """,
                    (project_id, content_hash),
                ).fetchone()
            if dup:
                dest.unlink(missing_ok=True)  # 不重複保存同樣的 bytes
                results.append({
                    "filename": original,
                    "ok": False,
                    "error": f"重複檔案：已存在 doc {dup[0]} ({dup[1]})",
                    "duplicate_of": dup[0],
                })
                continue

            # ── Extract text per file kind ────────────────────────────────
            page_map: list[int] | None = None
            if kind == "pdf":
                text, page_map = extract_text_with_pages(dest)
            elif kind == "image":
                text = extract_image_content(dest)
            elif kind == "docx":
                text = extract_docx(dest)
            elif kind == "pptx":
                text = extract_pptx(dest)
            elif kind == "text":
                text = extract_text_file(dest)
            elif kind == "audio":
                text = extract_audio_content(dest)
            else:
                raise ValueError(f"no extractor for kind={kind!r}")

            doc_id, chunk_count = _index_document(
                text,
                project_id=project_id,
                filename=stored_name,    # disk filename — used by re-chunk
                title=original,          # display name shown in UI
                source_type=kind,
                source_url=None,
                page_map=page_map,
                content_hash=content_hash,
            )
            # 圖片：額外算 CLIP visual embedding，方便 search_images
            _maybe_attach_image_embedding(doc_id, kind, dest)
            results.append({
                "filename": original,
                "ok": True,
                "id": doc_id,
                "chunk_count": chunk_count,
                "kind": kind,
            })
        except HTTPException as e:
            dest.unlink(missing_ok=True)
            results.append({"filename": original, "ok": False, "error": str(e.detail)})
        except Exception as e:
            dest.unlink(missing_ok=True)
            results.append({"filename": original, "ok": False, "error": f"{type(e).__name__}: {e}"})

    uploaded = sum(1 for r in results if r["ok"])
    failed = len(results) - uploaded
    log.info(
        "upload: project=%s uploaded=%d failed=%d files=%s",
        project_id, uploaded, failed, [r["filename"] for r in results],
    )
    return {"uploaded": uploaded, "failed": failed, "results": results}


@app.post("/api/documents/ingest_url")
def ingest_url(req: IngestUrlRequest):
    """Ingest a URL. Auto-detects YouTube/podcast hosts → downloads audio +
    transcribes with Whisper. Other URLs → fetch HTML + extract text."""
    url = req.url.strip()
    if not url:
        raise HTTPException(400, "url is required")
    _ensure_project_exists(req.project_id)

    # ── YouTube / 影音平台：下載音訊、Whisper 轉錄 ─────────────────
    if is_audio_video_url(url):
        try:
            saved_path, video_title = download_audio(url, UPLOAD_DIR)
            text = extract_audio_content(saved_path)
        except ValueError as e:
            raise HTTPException(400, str(e))

        title = video_title or url
        # 把磁碟檔名（saved_path.name）存進 documents.filename，rechunk 路徑
        # 才能用 _resolve_in_upload_dir 找回它，避免再次下載
        stored_disk_name = saved_path.name
        doc_id, chunk_count = _index_document(
            text,
            project_id=req.project_id,
            filename=stored_disk_name,
            title=title,
            source_type="audio",
            source_url=url,
        )
        return {
            "id": doc_id,
            "filename": title,
            "title": title,
            "source_url": url,
            "chunk_count": chunk_count,
            "kind": "audio",
        }

    # ── 一般網頁 ────────────────────────────────────────────────────
    try:
        text, title = fetch_and_extract(url)
    except FetchError as e:
        raise HTTPException(400, str(e))

    display_name = title or url
    doc_id, chunk_count = _index_document(
        text,
        project_id=req.project_id,
        filename=display_name,
        title=title,
        source_type="url",
        source_url=url,
    )
    return {
        "id": doc_id,
        "filename": display_name,
        "title": title,
        "source_url": url,
        "chunk_count": chunk_count,
    }


# ---------- conversation ----------

@app.get("/api/conversations")
def list_conversations(limit: int = 50):
    """Return recent conversations grouped by id.

    Sort: pinned first, then by last_activity DESC.
    `title` falls back to the latest user message if no custom title set.
    """
    with db() as conn:
        rows = conn.execute(
            """
            SELECT
                m.conversation_id,
                COUNT(*)                           AS msg_count,
                MAX(m.created_at)                  AS last_at,
                (
                    SELECT content
                    FROM messages
                    WHERE conversation_id = m.conversation_id AND role = 'user'
                    ORDER BY id DESC
                    LIMIT 1
                ) AS latest_user,
                cm.title                           AS custom_title,
                COALESCE(cm.pinned, FALSE)         AS pinned
            FROM messages m
            LEFT JOIN conversation_meta cm
                   ON cm.conversation_id = m.conversation_id
            GROUP BY m.conversation_id, cm.title, cm.pinned
            ORDER BY pinned DESC, last_at DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "id": r[0],
            "msg_count": r[1],
            "last_at": r[2].isoformat() if r[2] else None,
            "preview": (r[3] or "")[:80] or None,
            "title": r[4],            # None means "no custom title; use preview"
            "pinned": bool(r[5]),
        }
        for r in rows
    ]


class ConversationMetaUpdate(BaseModel):
    title: str | None = None
    pinned: bool | None = None


@app.patch("/api/conversations/{conversation_id}")
def update_conversation_meta(conversation_id: str, body: ConversationMetaUpdate):
    """Rename or pin/unpin a conversation. Either field may be omitted.

    Semantics:
      - `title` not in payload  → keep current title
      - `title = ""`            → clear custom title (list falls back to preview)
      - `title = "..."`         → set custom title
      - `pinned` not in payload → keep current pinned
      - `pinned = true/false`   → set
    """
    if body.title is None and body.pinned is None:
        raise HTTPException(400, "must provide at least one of `title` / `pinned`")

    title_provided = body.title is not None
    pinned_provided = body.pinned is not None
    new_title = body.title.strip() if title_provided and body.title else None  # "" → None

    with db() as conn:
        # Verify the conversation actually exists (has any messages)
        row = conn.execute(
            "SELECT 1 FROM messages WHERE conversation_id = %s LIMIT 1",
            (conversation_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "conversation not found")

        # 看 row 是否已經存在
        meta = conn.execute(
            "SELECT title, pinned FROM conversation_meta WHERE conversation_id = %s",
            (conversation_id,),
        ).fetchone()

        if meta is None:
            # 新增 row
            conn.execute(
                """
                INSERT INTO conversation_meta (conversation_id, title, pinned, updated_at)
                VALUES (%s, %s, %s, NOW())
                """,
                (
                    conversation_id,
                    new_title if title_provided else None,
                    body.pinned if pinned_provided else False,
                ),
            )
        else:
            # 已存在 → 只更新有提供的欄位
            old_title, old_pinned = meta
            final_title = new_title if title_provided else old_title
            final_pinned = body.pinned if pinned_provided else old_pinned
            conn.execute(
                """
                UPDATE conversation_meta
                   SET title = %s, pinned = %s, updated_at = NOW()
                 WHERE conversation_id = %s
                """,
                (final_title, final_pinned, conversation_id),
            )
    return {"ok": True}


@app.get("/api/conversations/{conversation_id}/messages")
def get_conversation_messages(conversation_id: str):
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content, created_at, feedback_rating
            FROM messages
            WHERE conversation_id = %s
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
    return [
        {
            "id": r[0],
            "role": r[1],
            "content": r[2],
            "created_at": r[3].isoformat(),
            "feedback_rating": r[4],   # 1 / -1 / null
        }
        for r in rows
    ]


class MessageFeedbackUpdate(BaseModel):
    rating: int | None = None  # 1 = up, -1 = down, 0 / null = clear
    note: str | None = None


@app.patch("/api/messages/{message_id}/feedback")
def update_message_feedback(message_id: int, body: MessageFeedbackUpdate):
    """Set / clear thumbs-up/down on an assistant message."""
    if body.rating not in (None, 0, 1, -1):
        raise HTTPException(400, "rating must be 1, -1, 0, or null")

    final_rating: int | None
    if body.rating in (None, 0):
        final_rating = None  # clear
    else:
        final_rating = body.rating

    with db() as conn:
        row = conn.execute(
            "SELECT role FROM messages WHERE id = %s",
            (message_id,),
        ).fetchone()
        if not row:
            raise HTTPException(404, "message not found")
        if row[0] != "assistant":
            raise HTTPException(400, "feedback only applies to assistant messages")
        conn.execute(
            "UPDATE messages SET feedback_rating = %s, feedback_note = %s WHERE id = %s",
            (final_rating, body.note, message_id),
        )
    return {"ok": True, "rating": final_rating}


@app.delete("/api/conversations/{conversation_id}")
def clear_conversation(conversation_id: str):
    deleted = conversation.clear(conversation_id)
    return {"ok": True, "deleted": deleted}


@app.get("/api/files/{filename}")
def serve_upload(filename: str):
    """Serve a file from uploads/ — used by the image-search UI to render thumbnails.

    Reuses `_resolve_in_upload_dir` for path-traversal protection. Disk filenames
    are UUID-prefixed at upload time so they're not guessable.
    """
    path = _resolve_in_upload_dir(filename)
    if not path.exists():
        raise HTTPException(404, "file not found")
    return FileResponse(path)


class ImageSearchRequest(BaseModel):
    query: str
    project_id: int
    top_k: int = 8


def _hybrid_image_search(query: str, project_id: int, top_k: int = 8) -> list[dict]:
    """Hybrid image search: CLIP visual + text-side (OCR / Vision-LLM) → RRF.

    Pure CLIP underperforms on text-heavy screenshots (Chinese meeting slides
    etc.) where OCR + Vision-caption text carries the discriminative signal.
    Fusing both ranks lets the right image rise regardless of why it matched.

    Used by both the `/api/search_images` endpoint and the agent
    `search_images` tool.
    """
    fetch_n = max(top_k * 4, 20)

    # 1. CLIP 視覺
    clip_doc_ids: list[int] = []
    clip_sim_by_id: dict[int, float] = {}
    try:
        from .clip_embed import embed_text
        q_vec = embed_text(query)
        with db() as conn:
            clip_rows = conn.execute(
                """
                SELECT id, 1 - (image_embedding <=> %s::vector) AS similarity
                FROM documents
                WHERE project_id = %s AND image_embedding IS NOT NULL
                ORDER BY image_embedding <=> %s::vector
                LIMIT %s
                """,
                (q_vec, project_id, q_vec, fetch_n),
            ).fetchall()
        for cid, sim in clip_rows:
            clip_doc_ids.append(cid)
            clip_sim_by_id[cid] = float(sim)
    except Exception as e:
        log.warning("hybrid_image_search: CLIP failed (%s) — text-only", e)

    # 2. 文字側 (post-filter 到 image docs)
    from .rag import search_chunks
    text_doc_ids: list[int] = []
    text_score_by_id: dict[int, float] = {}
    text_snippet_by_id: dict[int, str] = {}
    try:
        chunk_hits = search_chunks(query, project_id=project_id, top_k=fetch_n * 3)
        seen: set[int] = set()
        for c in chunk_hits:
            if c.get("source_type") != "image":
                continue
            did = c["document_id"]
            if did in seen:
                continue
            seen.add(did)
            text_doc_ids.append(did)
            text_score_by_id[did] = float(c.get("rerank_score") or c.get("similarity") or 0)
            text_snippet_by_id[did] = (c.get("content") or "")[:160]
            if len(text_doc_ids) >= fetch_n:
                break
    except Exception as e:
        log.warning("hybrid_image_search: text-side failed (%s) — clip-only", e)

    # 3. RRF fuse
    K = 60
    rrf: dict[int, float] = {}
    for rank, did in enumerate(clip_doc_ids):
        rrf[did] = rrf.get(did, 0) + 1.0 / (K + rank + 1)
    for rank, did in enumerate(text_doc_ids):
        rrf[did] = rrf.get(did, 0) + 1.0 / (K + rank + 1)
    if not rrf:
        return []

    fused_ids = sorted(rrf.keys(), key=lambda x: -rrf[x])[:top_k]
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, COALESCE(title, filename) AS label, filename,
                   source_type, source_url, summary
            FROM documents WHERE id = ANY(%s)
            """,
            (fused_ids,),
        ).fetchall()
    by_id = {r[0]: r for r in rows}
    out: list[dict] = []
    for did in fused_ids:
        r = by_id.get(did)
        if not r:
            continue
        out.append({
            "id": r[0], "label": r[1], "filename": r[2],
            "source_type": r[3], "source_url": r[4], "summary": r[5],
            "similarity": clip_sim_by_id.get(did),
            "text_score": text_score_by_id.get(did),
            "rrf_score": round(rrf[did], 4),
            "snippet": text_snippet_by_id.get(did),
        })
    return out


@app.post("/api/search_images")
def search_images(req: ImageSearchRequest):
    """Hybrid image search endpoint — returns top-K candidates.

    The agent uses a stricter top-1 + threshold variant via the tools layer.
    """
    if not req.query.strip():
        raise HTTPException(400, "query is required")
    _ensure_project_exists(req.project_id)
    top_k = max(1, min(int(req.top_k or 8), 30))
    return {
        "query": req.query,
        "results": _hybrid_image_search(req.query, req.project_id, top_k=top_k),
    }


@app.post("/api/projects/{project_id}/backfill_summaries")
def backfill_summaries(project_id: int, force: bool = False):
    """Generate summaries for every document in a project that lacks one.

    `force=true` re-summarizes everything (overwrites existing). Default only
    fills NULL slots. Returns per-doc result so caller can show a progress
    summary.
    """
    _ensure_project_exists(project_id)
    from .summary import summarize_document

    where_clause = "WHERE d.project_id = %s" + ("" if force else " AND d.summary IS NULL")
    with db() as conn:
        docs = conn.execute(
            f"""
            SELECT d.id, COALESCE(d.title, d.filename) AS label
            FROM documents d
            {where_clause}
            ORDER BY d.id
            """,
            (project_id,),
        ).fetchall()

    results: list[dict] = []
    for doc_id, label in docs:
        try:
            with db() as conn:
                chunk_rows = conn.execute(
                    "SELECT content FROM chunks WHERE document_id = %s ORDER BY chunk_index",
                    (doc_id,),
                ).fetchall()
            if not chunk_rows:
                results.append({"id": doc_id, "label": label, "ok": False, "error": "no chunks"})
                continue
            text = "\n\n".join(r[0] for r in chunk_rows)
            summary = summarize_document(text)
            if not summary:
                results.append({"id": doc_id, "label": label, "ok": False, "error": "summary empty"})
                continue
            with db() as conn:
                conn.execute(
                    "UPDATE documents SET summary = %s, summary_at = NOW() WHERE id = %s",
                    (summary, doc_id),
                )
            results.append({"id": doc_id, "label": label, "ok": True, "summary_chars": len(summary)})
        except Exception as e:
            log.warning("backfill summary failed doc=%s: %s", doc_id, e)
            results.append({"id": doc_id, "label": label, "ok": False, "error": str(e)[:120]})

    return {
        "scanned": len(docs),
        "succeeded": sum(1 for r in results if r["ok"]),
        "failed": sum(1 for r in results if not r["ok"]),
        "results": results,
    }


@app.post("/api/projects/{project_id}/backfill_image_embeddings")
def backfill_image_embeddings(project_id: int, force: bool = False):
    """Compute Jina-CLIP image embeddings for every image doc lacking one."""
    _ensure_project_exists(project_id)
    from .clip_embed import embed_image

    where_clause = "WHERE d.project_id = %s AND d.source_type = 'image'" + (
        "" if force else " AND d.image_embedding IS NULL"
    )
    with db() as conn:
        docs = conn.execute(
            f"""
            SELECT d.id, d.filename, COALESCE(d.title, d.filename) AS label
            FROM documents d
            {where_clause}
            ORDER BY d.id
            """,
            (project_id,),
        ).fetchall()

    results: list[dict] = []
    for doc_id, filename, label in docs:
        try:
            path = _resolve_in_upload_dir(filename)
            if not path.exists():
                results.append({"id": doc_id, "label": label, "ok": False, "error": "file missing on disk"})
                continue
            vec = embed_image(path)
            with db() as conn:
                conn.execute(
                    "UPDATE documents SET image_embedding = %s WHERE id = %s",
                    (vec, doc_id),
                )
            results.append({"id": doc_id, "label": label, "ok": True})
        except Exception as e:
            log.warning("backfill image embedding failed doc=%s: %s", doc_id, e)
            results.append({"id": doc_id, "label": label, "ok": False, "error": str(e)[:120]})

    return {
        "scanned": len(docs),
        "succeeded": sum(1 for r in results if r["ok"]),
        "failed": sum(1 for r in results if not r["ok"]),
        "results": results,
    }


@app.post("/api/documents/{doc_id}/reembed_image")
def reembed_image(doc_id: int):
    """Backfill CLIP image_embedding for an image doc that was uploaded before Tier 3."""
    with db() as conn:
        row = conn.execute(
            "SELECT source_type, filename FROM documents WHERE id = %s",
            (doc_id,),
        ).fetchone()
    if not row:
        raise HTTPException(404, "document not found")
    if row[0] != "image":
        raise HTTPException(400, "only image documents can be re-embedded")
    path = _resolve_in_upload_dir(row[1])
    if not path.exists():
        raise HTTPException(404, "image file no longer on disk")
    _maybe_attach_image_embedding(doc_id, "image", path)
    return {"ok": True}


@app.get("/api/projects/{project_id}/citation_stats")
def citation_stats(project_id: int, limit: int = 10):
    """Top-N most-cited documents in this project.

    Counts how many times each document_id appears in any assistant message's
    `cited_doc_ids` array. Joins back to documents to get titles.
    """
    _ensure_project_exists(project_id)
    limit = max(1, min(int(limit), 50))
    with db() as conn:
        rows = conn.execute(
            """
            SELECT d.id,
                   COALESCE(d.title, d.filename) AS label,
                   d.source_type,
                   COUNT(*) AS citation_count
            FROM messages m
            CROSS JOIN LATERAL unnest(m.cited_doc_ids) AS doc_id
            JOIN documents d ON d.id = doc_id
            WHERE d.project_id = %s
            GROUP BY d.id, d.title, d.filename, d.source_type
            ORDER BY citation_count DESC, d.id ASC
            LIMIT %s
            """,
            (project_id, limit),
        ).fetchall()
    return [
        {"id": r[0], "label": r[1], "source_type": r[2], "citation_count": r[3]}
        for r in rows
    ]


@app.post("/api/conversations/{conversation_id}/pop_last")
def pop_last_turn(conversation_id: str):
    """Remove the last user-assistant pair, return the last user message.

    Used by the regenerate flow: client calls this to clear the previous
    answer, then re-submits the user message via /api/query so the agent
    re-runs on the same input with whatever new state (KB updates, etc.).
    """
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, role, content FROM messages
            WHERE conversation_id = %s
            ORDER BY id DESC
            LIMIT 4
            """,
            (conversation_id,),
        ).fetchall()
        if not rows:
            raise HTTPException(404, "no messages in this conversation")

        # Find the last assistant message and the user message right before it
        last_assistant = next((r for r in rows if r[1] == "assistant"), None)
        last_user = next((r for r in rows if r[1] == "user"), None)
        if not last_user:
            raise HTTPException(400, "no user message to regenerate from")

        delete_ids: list[int] = []
        if last_assistant:
            delete_ids.append(last_assistant[0])
        delete_ids.append(last_user[0])

        conn.execute(
            "DELETE FROM messages WHERE id = ANY(%s)",
            (delete_ids,),
        )

    return {"ok": True, "last_user_content": last_user[2]}


# ---------- web tools ----------

@app.get("/api/web/probe")
def probe_url(url: str):
    """Diagnostic endpoint: tells you exactly which stage of fetching failed."""
    return web_probe(url)


# ---------- settings ----------

@app.get("/api/settings")
def get_settings():
    # Active LLM model — picked by current provider, so UI always shows the
    # one that's actually answering questions
    if settings.llm_provider == "openai":
        active_llm = settings.openai_model
    elif settings.llm_provider == "anthropic":
        active_llm = settings.anthropic_model
    else:
        active_llm = settings.groq_model

    return {
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "reranker_enabled": settings.reranker_enabled,
        "reranker_model": settings.reranker_model,
        "reranker_fetch_k": settings.reranker_fetch_k,
        "embedding_model": settings.embedding_model,
        "llm_provider": settings.llm_provider,
        "llm_model": active_llm,
        "groq_model": settings.groq_model,  # kept for backward compat
        "vision_caption_enabled": settings.vision_caption_enabled,
        "vision_model": settings.vision_model,
        "whisper_model": settings.whisper_model,
        "whisper_language": settings.whisper_language or "auto",
    }


# ---------- rechunk ----------

def _rechunk_document(conn, doc_id: int, source_type: str, source_url: str | None, filename: str) -> int:
    """Re-chunk a single document. Returns new chunk count, or raises on failure."""
    page_map: list[int] | None = None
    if source_type == "pdf":
        path = _resolve_in_upload_dir(filename)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found on disk: {path}")
        text, page_map = extract_text_with_pages(path)
    elif source_type == "image":
        path = _resolve_in_upload_dir(filename)
        if not path.exists():
            raise FileNotFoundError(f"image not found on disk: {path}")
        text = extract_image_content(path)
    elif source_type == "docx":
        path = _resolve_in_upload_dir(filename)
        if not path.exists():
            raise FileNotFoundError(f"docx not found on disk: {path}")
        text = extract_docx(path)
    elif source_type == "pptx":
        path = _resolve_in_upload_dir(filename)
        if not path.exists():
            raise FileNotFoundError(f"pptx not found on disk: {path}")
        text = extract_pptx(path)
    elif source_type == "text":
        path = _resolve_in_upload_dir(filename)
        if not path.exists():
            raise FileNotFoundError(f"text file not found on disk: {path}")
        text = extract_text_file(path)
    elif source_type == "audio":
        path = _resolve_in_upload_dir(filename)
        if not path.exists():
            raise FileNotFoundError(f"audio file not found on disk: {path}")
        text = extract_audio_content(path)
    else:
        if not source_url:
            raise ValueError("no source_url for url document")
        text, _ = fetch_and_extract(source_url)

    from .chunking import chunk_text_with_offsets
    pairs = chunk_text_with_offsets(text)
    if not pairs:
        raise ValueError("no chunks after re-chunking")

    chunks = [c for c, _ in pairs]
    vectors = embed(chunks)

    # 重算 page_start
    page_starts: list[int | None] = [None] * len(pairs)
    if page_map:
        from bisect import bisect_left
        for idx, (_, offset) in enumerate(pairs):
            page_idx = bisect_left(page_map, offset)
            if page_idx < len(page_map):
                page_starts[idx] = page_idx + 1

    conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
    with conn.cursor() as cur:
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors)):
            cur.execute(
                "INSERT INTO chunks (document_id, chunk_index, content, embedding, page_start) "
                "VALUES (%s, %s, %s, %s, %s)",
                (doc_id, idx, chunk, vec, page_starts[idx]),
            )
    conn.execute(
        "UPDATE documents SET chunk_size = %s, chunk_overlap = %s WHERE id = %s",
        (settings.chunk_size, settings.chunk_overlap, doc_id),
    )
    return len(chunks)


@app.post("/api/projects/{project_id}/rechunk")
def rechunk_project(project_id: int):
    """Re-chunk all documents in a project using the current chunk_size/chunk_overlap settings."""
    _ensure_project_exists(project_id)

    with db() as conn:
        docs = conn.execute(
            "SELECT id, source_type, source_url, filename FROM documents WHERE project_id = %s ORDER BY id",
            (project_id,),
        ).fetchall()

    results = []
    for doc_id, source_type, source_url, filename in docs:
        try:
            with db() as conn:
                new_count = _rechunk_document(conn, doc_id, source_type, source_url, filename)
            results.append({"id": doc_id, "filename": filename, "ok": True, "chunk_count": new_count})
        except Exception as e:
            results.append({"id": doc_id, "filename": filename, "ok": False, "error": str(e)})

    # rechunk 換掉了所有 chunk → BM25 索引整個失效
    from .rag import _invalidate_bm25_cache
    _invalidate_bm25_cache(project_id)

    return {
        "rechunked": sum(1 for r in results if r["ok"]),
        "failed": sum(1 for r in results if not r["ok"]),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "documents": results,
    }


# ---------- query ----------

@app.post("/api/query")
def query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(400, "query must not be empty")
    _ensure_project_exists(req.project_id)

    use_agent = (req.mode or "agent") == "agent"
    cid = req.conversation_id or None

    # Pull prior history from DB once at request start
    history = conversation.load_history(cid) if cid else []
    log.info(
        "query: project=%s mode=%s history_pairs=%d query=%r",
        req.project_id, "agent" if use_agent else "rag", len(history) // 2, req.query[:80],
    )

    def event_stream():
        answer_parts: list[str] = []
        last_sources: list[dict] = []   # 最近一次 'sources' event 的 payload
        if use_agent:
            generator = run_agent(req.query, project_id=req.project_id, history=history)
        else:
            generator = stream_answer(
                req.query, project_id=req.project_id, top_k=req.top_k, history=history
            )
        for event in generator:
            if event["type"] == "delta":
                answer_parts.append(event["data"])
            elif event["type"] == "sources":
                # agent 會多次發 sources event（每次新 tool result），最後一次最完整
                last_sources = event.get("data", []) or []
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        # 從 sources 提取 KB 引用文件 id（dedup）給 DataViz
        cited_ids: list[int] = []
        seen: set[int] = set()
        for s in last_sources:
            if s.get("kind") == "kb":
                did = s.get("document_id")
                if isinstance(did, int) and did not in seen:
                    seen.add(did)
                    cited_ids.append(did)

        # Persist this turn so follow-up queries have context
        if cid and answer_parts:
            asst_id = conversation.append_turn(
                cid, req.query, "".join(answer_parts), cited_doc_ids=cited_ids or None,
            )
            log.info(
                "query: persisted conv=%s asst_id=%s assistant_chars=%d cited=%d",
                cid, asst_id, sum(len(p) for p in answer_parts), len(cited_ids),
            )
            # 告訴前端這則 assistant 的 message_id，使用者才能 👍/👎
            if asst_id is not None:
                yield f"data: {json.dumps({'type': 'persisted', 'data': {'assistant_message_id': asst_id}}, ensure_ascii=False)}\n\n"
        else:
            log.warning("query: NOT persisted cid=%s answer_parts=%d", cid, len(answer_parts))

    return StreamingResponse(event_stream(), media_type="text/event-stream")
