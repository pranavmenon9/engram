# Engram

Multi-user agentic RAG knowledge assistant with MCP memory. An *engram* is the trace a memory leaves
in the brain. Upload documents (PDF, Markdown, web URLs) into workspaces, ask questions, get cited
answers, with web-search fallback and per-user memory. See [PLAN.md](PLAN.md) for the roadmap and
[PROGRESS.md](PROGRESS.md) for what each phase delivered.

**Status: Phase 0 (ingestion) done.** Question answering starts in Phase 1.

## Architecture (Phase 0)

```
 PDF / .md / URL ──► loader ──► clean + chunk ──► BGE embeddings (CPU) ──► Qdrant
        │                                                                   ▲
        └── status row in SQLite: processing → ready | failed(reason)       │
 search(user, workspace, query) ── always filtered by user_id + workspace ──┘
```

## Setup

```powershell
conda create -n engram python=3.11 -y
conda activate engram
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
copy .env.example .env      # then add your GROQ_API_KEY (needed from Phase 1)
docker compose up -d        # Qdrant; or leave QDRANT_URL empty in .env to use embedded Qdrant
```

## Try it

```powershell
python scripts/ingest_folder.py data/sample_docs
python scripts/search.py "how to reduce overfitting"
uvicorn app.api.main:app --reload     # upload API, docs at http://localhost:8000/docs
pytest
```

## Results

Not measured yet (evaluation starts in Phase 2).
