import psycopg
from pgvector.psycopg import register_vector
from contextlib import contextmanager
from .config import settings

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS projects (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO projects (name, description)
VALUES ('Default', 'Initial knowledge base')
ON CONFLICT (name) DO NOTHING;

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    filename TEXT NOT NULL,
    title TEXT,
    source_type TEXT NOT NULL DEFAULT 'pdf',
    source_url TEXT,
    project_id INT REFERENCES projects(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- migration for existing DBs created before phase 2
ALTER TABLE documents ADD COLUMN IF NOT EXISTS source_url TEXT;

-- migration for existing DBs created before phase 4
ALTER TABLE documents ADD COLUMN IF NOT EXISTS project_id INT REFERENCES projects(id) ON DELETE CASCADE;
UPDATE documents SET project_id = (SELECT id FROM projects WHERE name = 'Default') WHERE project_id IS NULL;
ALTER TABLE documents ALTER COLUMN project_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS documents_project_id_idx ON documents(project_id);

-- migration: SHA-256 of uploaded file contents → 用來偵測重複上傳
ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;
CREATE INDEX IF NOT EXISTS documents_project_hash_idx
    ON documents(project_id, content_hash) WHERE content_hash IS NOT NULL;

-- Tier 3: 每份文件 LLM 摘要
ALTER TABLE documents ADD COLUMN IF NOT EXISTS summary TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS summary_at TIMESTAMPTZ;

-- Tier 3: 圖片的 CLIP / Jina-CLIP 多模態 embedding (768-dim, jina-clip-v1)
-- 只有 source_type='image' 的文件會填這欄；NULL 表示尚未產生或不適用
ALTER TABLE documents ADD COLUMN IF NOT EXISTS image_embedding VECTOR(768);
CREATE INDEX IF NOT EXISTS documents_image_emb_hnsw_idx
    ON documents USING hnsw (image_embedding vector_cosine_ops)
    WHERE image_embedding IS NOT NULL;

-- migration: track which chunk settings were used when indexing each document
ALTER TABLE documents ADD COLUMN IF NOT EXISTS chunk_size INTEGER;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS chunk_overlap INTEGER;

CREATE TABLE IF NOT EXISTS chunks (
    id SERIAL PRIMARY KEY,
    document_id INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384),
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS chunks_document_id_idx ON chunks(document_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- migration: track which PDF page each chunk starts on (NULL for non-PDF)
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS page_start INTEGER;

-- conversation history (replaces in-process dict; survives restarts)
CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS messages_conv_idx ON messages(conversation_id, id);

-- Tier 2: 答案評價（assistant 訊息）+ 引用文件追蹤（用於 DataViz）
ALTER TABLE messages ADD COLUMN IF NOT EXISTS feedback_rating SMALLINT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS feedback_note TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS cited_doc_ids INTEGER[];

-- per-conversation metadata: optional title (rename) + pinned flag.
-- Only conversations that have been renamed/pinned have a row; lookups
-- LEFT JOIN so untouched conversations still work.
CREATE TABLE IF NOT EXISTS conversation_meta (
    conversation_id TEXT PRIMARY KEY,
    title TEXT,
    pinned BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);
"""


def get_conn():
    conn = psycopg.connect(settings.database_url, autocommit=False)
    register_vector(conn)
    return conn


@contextmanager
def db():
    conn = get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_schema():
    with db() as conn:
        conn.execute(SCHEMA_SQL)
