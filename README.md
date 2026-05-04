# Personal Research Assistant — Phase 1

PDF → chunk → embed → pgvector → Claude RAG with streaming answers.

## Stack

- **Backend**: FastAPI + psycopg + pgvector + sentence-transformers + Anthropic SDK
- **Frontend**: Next.js 16 + Tailwind v4
- **DB**: PostgreSQL 17 with `vector` extension
- **Embeddings**: `paraphrase-multilingual-MiniLM-L12-v2` (384 dims, local, multilingual)
- **LLM**: Groq (`llama-3.3-70b-versatile`) by default, or Claude — switch via `LLM_PROVIDER` in `.env`

## One-time setup

Already done during scaffolding:

- `brew install pgvector node`
- Database `research_assistant` created with `vector` extension enabled
- Python venv at `backend/.venv` with deps installed
- Frontend deps installed

## Before running

Edit `backend/.env` and set the relevant key for your chosen provider:

**Groq (default, free tier):**
```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
GROQ_MODEL=llama-3.3-70b-versatile
```
Get a key at https://console.groq.com/keys.

**Anthropic Claude (alternative):**
```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```
Get a key at https://console.anthropic.com.

## Running

Open two terminals.

**Backend** (port 8000):

```bash
cd "/Users/alexting/Desktop/claude project/research-assistant/backend"
.venv/bin/uvicorn app.main:app --reload --port 8000
```

First run downloads the embedding model (~120MB) — takes a minute.

**Frontend** (port 3000):

```bash
cd "/Users/alexting/Desktop/claude project/research-assistant/frontend"
npm run dev
```

Then open http://localhost:3000.

## Flow

1. Upload a PDF from the sidebar.
2. Backend extracts text, chunks it (~800 chars, 100 overlap), embeds each chunk, stores in `chunks` table.
3. Ask a question in the chat.
4. Backend embeds the query, does cosine similarity search in pgvector (HNSW index), takes top 5 chunks, builds a prompt with inline source markers, streams Claude's answer back via SSE.
5. Frontend renders the stream incrementally and shows the retrieved source chunks.

## Project layout

```
research-assistant/
├── backend/
│   ├── .venv/
│   ├── .env                 # your config (gitignored)
│   ├── .env.example
│   ├── app/
│   │   ├── main.py          # FastAPI routes
│   │   ├── config.py        # settings
│   │   ├── db.py            # pgvector schema + conn
│   │   ├── pdf.py           # pypdf extraction
│   │   ├── chunking.py      # sliding-window splitter
│   │   ├── embeddings.py    # sentence-transformers wrapper
│   │   └── rag.py           # retrieval + Claude streaming
│   ├── uploads/             # saved PDFs
│   └── requirements.txt
└── frontend/
    ├── .env.local           # NEXT_PUBLIC_API_BASE
    └── src/app/page.tsx     # chat UI
```

## Schema

```sql
documents (id, filename, title, source_type, created_at)
chunks    (id, document_id, chunk_index, content, embedding vector(384), metadata, created_at)
```

Index: `HNSW (embedding vector_cosine_ops)`.

## Phase 1 → 2 next steps

- Accept URL input, fetch + readability-extract, feed into the same pipeline.
- Better chunking for HTML (respect headings).
- Per-document metadata (author, URL, published date).
