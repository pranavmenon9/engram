# Engram

Multi-user agentic RAG knowledge assistant with MCP memory. An *engram* is the trace a memory leaves
in the brain. Upload documents (PDF, Markdown, web URLs) into workspaces, ask questions, get cited
answers, with web-search fallback and per-user memory. See [PLAN.md](PLAN.md) for the roadmap and
[PROGRESS.md](PROGRESS.md) for what each phase delivered.

**Status: Phase 2 (evaluation set and baseline) done.** Hybrid search and reranking come in Phase 3.

## Architecture (Phase 1)

```
 PDF / .md / URL ──► loader ──► clean + chunk ──► BGE embeddings (CPU) ──► Qdrant
        │                                                                   ▲
        └── status row in SQLite: processing → ready | failed(reason)       │
 search(user, workspace, query) ── always filtered by user_id + workspace ──┘

 question ─► embed ─► top-5 chunks ─► Groq LLM (gpt-oss) ─► answer with [file, page]
                          │                                  citations, or "I couldn't
                          └── empty / no match ─────────────► find this in your documents"
 Streamlit chat page  ──HTTP──►  FastAPI  (/ask, uploads, status)
```

## Setup

```powershell
conda create -n engram python=3.11 -y
conda activate engram
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
copy .env.example .env      # then add your GROQ_API_KEY (free at console.groq.com)
docker compose up -d        # Qdrant; or leave QDRANT_URL empty in .env to use embedded Qdrant
```

## Try it

```powershell
python scripts/ingest_folder.py data/sample_docs
python scripts/search.py "how to reduce overfitting"
uvicorn app.api.main:app --reload     # API, docs at http://localhost:8000/docs
streamlit run ui/app.py               # chat page at http://localhost:8501 (needs the API running)
pytest
```

## Results

Baseline = Phase 1 pipeline (BGE-small dense search, top-5, chunks of 1000 characters, no reranker).
Evaluated on 54 public documents (34 arXiv papers, 15 Wikipedia pages, 5 scikit-learn guides) with
159 hand-reviewed questions. Re-run with `python eval/run_eval.py`; raw numbers in
`eval/results/baseline.json`.

**Retrieval** (all 135 answerable questions, no LLM involved)

| Question type | n | hit@5 | MRR | doc hit@5 | all gold passages @5 |
|---|---|---|---|---|---|
| single-document | 95 | 0.821 | 0.664 | 0.937 | n/a |
| multi-document | 40 | 0.900 | 0.770 | 1.000 | 0.350 |
| all answerable | 135 | 0.844 | 0.695 | 0.956 | n/a |

**Answering** (gpt-oss-20b; a random sample of 25 answerable questions plus all 24 unanswerable ones)

| Metric | Value |
|---|---|
| Latency per question (mean / median / p95) | 11.0 s / 12.1 s / 15.2 s |
| Tokens per question (mean) | 1,614 |
| Answers that carry a citation (answerable) | 72% (n=25) |
| False refusals (answerable but refused) | 16% (n=25) |
| Correct refusals on unanswerable questions | 83% (n=24) |
| RAGAS faithfulness / answer relevancy | 0.917 / 0.947 (judged on only n=8) |

The answering numbers rest on small samples (one question moves them by several points), so treat
them as a rough baseline. Cost is $0 (free-tier Groq, local embeddings).
