# Engram

Multi-user agentic RAG knowledge assistant with MCP memory. An *engram* is the trace a memory leaves
in the brain. Upload documents (PDF, Markdown, web URLs) into workspaces, ask questions, get cited
answers, with web-search fallback and per-user memory. See [PLAN.md](PLAN.md) for the roadmap and
[PROGRESS.md](PROGRESS.md) for what each phase delivered.

**Status: Phase 3 (better retrieval) done.** The agent (LangGraph, web fallback, router) comes in Phase 4.

## Architecture (Phase 3)

```
 PDF / .md / URL ──► loader ──► clean + chunk ──► BGE embeddings (CPU) ──► Qdrant
        │                                                                   ▲
        └── status row in SQLite: processing → ready | failed(reason)       │
 search(user, workspace, query) ── always filtered by user_id + workspace ──┘

 question ─► dense search (Qdrant) ──┐
          └► BM25 keyword search ───┴─► Reciprocal Rank Fusion (top 20) ─► BGE cross-encoder
                                         rerank ─► top-5 ─► Groq LLM (gpt-oss) ─► answer with
                                         [file, page] citations, or "I couldn't find this in
                                         your documents"   (RETRIEVAL_MODE: dense | hybrid | hybrid_rerank)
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

Evaluated on 54 public documents (34 arXiv papers, 15 Wikipedia pages, 5 scikit-learn guides) with
159 hand-reviewed questions (95 single-document, 40 multi-document, 24 unanswerable). Everything
is re-runnable with `python eval/run_eval.py`; raw numbers are in `eval/results/`.
Embeddings: BGE-small, chunks of 1000 characters, top-5, reranker: BAAI/bge-reranker-base (CPU).

**Retrieval: dense vs hybrid vs hybrid + rerank** (all 135 answerable questions, no LLM involved)

| Setup | hit@5 | MRR | doc hit@5 | single-doc hit@5 | multi-doc: all passages @5 | retrieval time / question |
|---|---|---|---|---|---|---|
| Dense (Phase 2 baseline) | 0.844 | 0.695 | 0.956 | 0.821 | 0.350 | 0.4 s |
| Hybrid (dense + BM25, RRF) | 0.889 | 0.779 | 0.985 | 0.884 | 0.325 | 0.5 s |
| **Hybrid + rerank (default)** | **0.941** | **0.804** | **0.993** | **0.947** | 0.325 | 23.3 s |

Hybrid search adds exact-term matching to meaning-based search, and the cross-encoder reranker then
re-reads the top 20 candidates, which lifts hit@5 by 10 points over the baseline. Reranking
costs about 23 s per question on a CPU-only laptop, so it is the accurate setting, not the fast one.
Finding *both* passages of a multi-document question did not improve with any setup (0.325 to 0.350);
that needs a different approach (Phase 4).

**Chunk size** (overlap matching, 135 questions; chunk size 1000 is what the golden set was cut from)

| Chunk size | dense hit@5 | dense MRR | hybrid hit@5 | hybrid MRR |
|---|---|---|---|---|
| 500 (9,244 chunks) | 0.837 | 0.695 | 0.896 | 0.744 |
| 1000 (4,667 chunks) | 0.844 | 0.695 | 0.889 | 0.779 |
| 1500 | 0.844 | 0.686 | 0.926 | 0.783 |

1000 was kept. 1500 scores higher with hybrid, but larger chunks overlap the reference passage more
easily and fill the prompt with more text, so the gain may not carry over to real answer quality.

**Answering** (gpt-oss-20b; the same random sample of 25 answerable + all 24 unanswerable questions in both runs)

| Metric | Dense baseline | Hybrid + rerank |
|---|---|---|
| Latency per question (mean / p95) | 11.0 s / 15.2 s | 28.3 s / 35.2 s |
| Tokens per question (mean) | 1,614 | 1,601 |
| Answers that carry a citation (n=25) | 72% | 68% |
| False refusals on answerable (n=25) | 16% | 12% |
| Correct refusals on unanswerable (n=24) | 83% | 83% |
| RAGAS faithfulness / answer relevancy (n=8 judged) | 0.917 / 0.947 | 0.979 / 0.944 |

These samples are small (one question moves a rate by 4 points), so the differences in this table
are within noise: better retrieval did not visibly change the final answers here. The retrieval
table above, which uses all 135 questions, is the reliable result. Cost is $0 (free-tier Groq,
local models).
