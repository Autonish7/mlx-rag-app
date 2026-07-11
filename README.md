# local-mlx-rag

A **local, private, free** "chat with your documents" (RAG) assistant, powered by
[MLX](https://github.com/ml-explore/mlx) — Apple's on-device ML framework — running
a free open model on Apple Silicon. Everything runs on your Mac; no data leaves it.

This is a **learning project**, built one phase at a time.

## Setup

```bash
# Virtual environment (Python 3.12) — created with uv, lives outside the repo:
uv venv --python 3.12 ~/Environments/mlx-rag-venv
source ~/Environments/mlx-rag-venv/bin/activate

# Install dependencies:
uv pip install -r requirements.txt
```

## Roadmap

- [x] **Phase 0** — Environment (Python 3.12 venv, MLX installed)
- [x] **Phase 1** — Terminal chat with a local model (`chat.py`): streaming, multi-turn memory
- [x] **Phase 2** — Internals covered while building chat.py: tokens, streaming, chat templates, system prompts, temperature/sampling
- [x] **Phase 3** — RAG: `phase3_embeddings.py` (embeddings/similarity demo), `phase3_rag.py` (full pipeline demo), `rag_chat.py` (interactive RAG chatbot: point at any PDF/txt, streaming + memory + sources)
- [x] **Phase 4** — Postgres + pgvector: `db.py` (schema + search), `ingest.py` (folder-scan ingestion with content-hash dedup), `rag_chat_db.py` (DB-backed chat across the whole library). Docs live in `docs/`.
- [x] **Phase 4+** — Tool use / mini-agent: `rag_agent.py` routes each question to a tool: `search_documents` (chunk-level RAG), `find_documents_about` (document-level topic search — finds ALL relevant docs), `list_documents` / `count_chunks` (SQL). Fixes both metadata questions and the "which documents cover topic X" crowding problem.
- [x] **Phase 5** — FastAPI backend: `engine.py` (shared brain), `server.py` (`/health`, `/documents`, `/chat` streaming SSE, CORS, disconnect-safe via producer thread). `rag_agent.py` refactored to a thin CLI on the same engine.
- [x] **Phase 6** — React frontend (`frontend/`): Vite + React chat UI that streams `/chat` via `fetch` + ReadableStream, shows the routing tool + sources, and keeps conversation history.

## Running the whole app

```bash
# 1) Backend (terminal 1) — in the activated venv:
uvicorn server:app --host 127.0.0.1 --port 8000

# 2) Frontend (terminal 2):
cd frontend && npm run dev        # open http://localhost:5173

# (Ingest documents any time:)  python ingest.py
```

Endpoints: `GET /health`, `GET /documents`, `POST /chat {question, history}` (streams SSE).

## Hardware

Built and tested on an Apple M5 Pro (48 GB unified memory).
