# Progress log

## Phase 0: Setup and ingestion (2026-12-05)
### What was built
- Repo skeleton, git remote `origin` -> github.com/pranavmenon9/engram, `.gitignore` (keeps `.env` and local DBs out), `.env.example`, `requirements.txt`, `docker-compose.yml` (Qdrant).
- `app/config.py`: all settings (models, chunk size, DB paths) from `.env`.
- `app/ingestion/loaders.py`: PDF (PyMuPDF, keeps page numbers), Markdown/txt (split by heading), web URL (trafilatura; blocks localhost/private addresses so users can't make the server fetch internal URLs).
- `app/ingestion/chunker.py`: cleans text, splits at paragraph/sentence boundaries into ~1000-character chunks with 150-character overlap.
- `app/ingestion/embedder.py`: local BGE-small embeddings on CPU (queries get BGE's instruction prefix).
- `app/ingestion/store.py`: Qdrant wrapper. Every chunk stores user, workspace, doc id, file name, page/section. `search()` requires user and workspace and always filters on both (data isolation).
- `app/ingestion/status.py`: SQLite table with `processing -> ready | failed (reason)`.
- `app/ingestion/pipeline.py`: load -> chunk -> embed -> store; never raises, failures become `failed` + reason.
- `app/api/main.py`: `POST /workspaces/{ws}/documents` (file or URL, returns 202 immediately, work runs in a background task), `GET /documents/{id}`, `GET /workspaces/{ws}/documents`. User comes from a placeholder `X-User-Id` header until JWT in Phase 6.
- `scripts/ingest_folder.py` (one-command ingestion with a background thread pool), `scripts/search.py`, `scripts/make_sample_pdf.py`; sample docs in `data/sample_docs/` (`empty.md` is deliberately empty to demonstrate a `failed` status).
- 22 pytest tests (chunker, loaders, pipeline, isolation, API) using a fake embedder and in-memory Qdrant, so they run in seconds without downloads.

### How to run / try it
```
conda activate engram
python scripts/ingest_folder.py data/sample_docs
python scripts/search.py "how to reduce overfitting" --top-k 3
uvicorn app.api.main:app --reload
pytest
```

### Results
Not a retrieval-quality measurement (that starts in Phase 2). Observed on this machine:
- `ingest_folder.py data/sample_docs`: neural_networks.pdf ready (2 chunks), overfitting.md ready (3), rag_notes.md ready (3), empty.md failed ("Markdown file is empty").
- Search "how to reduce overfitting" returned overfitting.md > Overfitting first (score 0.795); "how does self-attention work?" returned neural_networks.pdf page 2 first (0.671).
- `pytest`: 22 passed.

### Key concepts to understand
- **Chunking with overlap**: documents are cut into pieces small enough to embed precisely; overlap repeats a little text so a fact on a boundary is still found. Size is a trade-off we tune in Phase 3.
- **Embeddings and cosine search**: an embedding model turns text into a vector; similar meaning gives nearby vectors. Qdrant returns the chunks closest to the question's vector.
- **Metadata filtering for isolation**: each chunk is tagged with user and workspace, and every search filters on them, so one user cannot retrieve another's data.
- **Background processing with status**: the upload returns at once and a worker does the slow parsing/embedding, writing `processing/ready/failed` to a database the client can poll.
- **Idempotent ingestion**: chunk ids are derived from document id + chunk number, and old chunks are deleted first, so re-running never creates duplicates.

### Interview questions to practise
- Why chunk documents, and how would you choose chunk size and overlap?
- Why does BGE need a prefix on queries but not documents?
- How do you guarantee one user can't retrieve another user's chunks?
- Why process uploads in the background, and what happens if processing crashes?
- What is SSRF and how does the URL loader defend against it?

### What's left
- Phase 1 basic RAG + citations; 2 evaluation; 3 hybrid + rerank; 4 LangGraph agent; 5 Graphiti memory; 6 product + deploy; 7 MCP server (stretch).
- Known issues / shortcuts: Docker is not installed on this laptop, so Qdrant ran in embedded on-disk mode (`QDRANT_URL` empty in `.env`); `docker-compose.yml` is written but untested here. FastAPI `BackgroundTasks` run in-process, so a server restart mid-processing leaves a document stuck on `processing` (a startup cleanup is a later improvement). Scanned PDFs (no text layer) fail with a clear reason; OCR is not supported. URL ingestion was unit-tested only for blocking bad URLs, not against a live page. No login yet (placeholder header). The Groq key is not used until Phase 1.

### Phase 0 follow-up fixes (2026-12-05)
- **Restart issue fixed**: `DocumentRegistry.fail_interrupted()` (`app/ingestion/status.py`) runs from the FastAPI startup hook (`app/api/main.py`) and marks every document still `processing` as `failed` with reason "interrupted by restart". Documents already `ready` are untouched. Two new tests (registry-level and API-startup); `pytest`: 24 passed.
- **Live URL test**: ingested https://en.wikipedia.org/wiki/Retrieval-augmented_generation through `scripts/ingest_folder.py --url ... --workspace urltest`: status `ready`, 24 chunks, page title captured as the section. Searching "what is retrieval-augmented generation" returned the intro chunk first (score 0.862). The "known issue" about stuck documents and untested URLs is now resolved.
- Re-queueing (instead of failing) was not chosen: failing is simpler and the user can re-upload.

### Phase 0 bug fix: duplicate chunks on re-ingest (2026-12-06)
- **Cause**: each ingest created a document with a random id, so re-running added a second set of chunks (the "delete old chunks first" step only deleted the new, empty id).
- **Fix chosen: stable id from user + workspace + file name (or URL)** (`DocumentRegistry.make_id`, SHA-256 of the three parts). Re-ingesting the same name replaces the old version: the status row is reset to `processing` (`INSERT OR REPLACE`) and old chunks are deleted before the new ones are written, so a failed re-ingest leaves no stale chunks.
  Why not a content hash: an *edited* file would get a new hash and the old version would stay in the index next to the new one. Name-based identity gives "replace" semantics. The trade-off: two different files with the same name in one workspace overwrite each other, which is the expected behaviour for an upload. The same name under another user or workspace stays separate. The API now uses the original upload name as the identity (not the stored path with its random prefix).
- **Tests added** (25 passing): same file twice gives one document and one chunk; edited file replaces old content; same name for another user/workspace is separate; API re-upload replaces.
- **Cleaned local data**: deleted `data/qdrant_local` and `data/engram.db` (derived data, fully rebuildable) and re-ingested `data/sample_docs` twice: 8 chunks and 4 document rows both times, and each search result now appears once. The earlier Wikipedia test workspace was dropped with it.
- `scripts/search.py` prints chunk text with real line breaks; `embedder.py` uses `get_embedding_dimension()` (FutureWarning gone).

## Phase 1: Basic RAG with citations (2026-12-06)
### What was built
- `app/rag/answer.py`: `ask()` = embed the question -> top-5 chunks for this user+workspace -> prompt the LLM -> answer with inline `[file, page]` citations. Each passage is shown to the model with its exact citation tag; afterwards the code checks every cited tag against the chunks really retrieved and drops invented ones. If the model replies with the fixed sentence "I couldn't find this in your documents." (or the workspace has no chunks, in which case the LLM is not called at all) the result is `found=false` with no citations. The system prompt also tells the model to treat passages as untrusted text.
- `app/rag/llm.py`: small Groq wrapper (`complete(system, user)`), temperature 0, so tests can use a fake and Phase 4 can swap models.
- `app/api/main.py`: new `POST /ask` (`{question, workspace, top_k}` -> `{answer, found, citations[]}`); 503 if the Groq key is missing.
- `ui/app.py`: minimal Streamlit chat page (sidebar: user, workspace, upload or URL ingest with status, document list; main: chat with an expandable "Sources" panel per answer).
- Config: `GROQ_MODEL_SMALL/LARGE` are now `openai/gpt-oss-20b` / `openai/gpt-oss-120b`, answers use the large one (`ANSWER_MODEL=large`). 11 new tests (34 total, all passing) with a fake LLM.

### How to run / try it
```
conda activate engram
uvicorn app.api.main:app --reload
streamlit run ui/app.py        # then open http://localhost:8501
pytest
```
Ingest first if you have not: `python scripts/ingest_folder.py data/sample_docs`. If you already have the API running, restart it so it picks up the new code and the key in `.env`. Embedded Qdrant allows only one running process at a time, so stop the API before running `scripts/search.py` or `ingest_folder.py`.

### Results
Not an evaluation (that is Phase 2): a live smoke test of 7 questions on the 3 sample documents, run by `python` against real Groq + BGE:
- 4 answerable questions: all answered, each with the correct citation (overfitting.md > Overfitting; neural_networks.pdf, page 2; rag_notes.md > Chunking; overfitting.md > Cross-validation).
- 3 unanswerable questions (capital of France, 2018 World Cup, "what learning rate should I use" which the docs only describe vaguely): all returned "I couldn't find this in your documents."
- Latency about 0.4-1.0 s per question after warm-up; the very first question after a server start is slow (about a minute here) because the BGE model loads then.
- Seven questions is far too few to claim quality. Hit rate, faithfulness etc. come in Phase 2.

### Key concepts to understand
- **RAG prompt**: the retrieved chunks are pasted into the prompt with the question, and the model is told to answer only from them. This grounds the answer in your documents instead of the model's memory.
- **Citation checking**: asking the model to cite is not enough; models can invent sources. We give each chunk a tag, require the model to copy it, then keep only tags that match real retrieved chunks.
- **Abstention ("I couldn't find this")**: a fixed refusal sentence makes the "not in the documents" case detectable in code. It is the first defence against hallucination; Phase 4 adds web fallback and grounding checks.
- **Temperature 0**: removes randomness so the same question gives the same answer, which matters for evaluation later.
- **Prompt injection basics**: document text is untrusted input. Marking it as data helps but is not a guarantee, which is why Phase 4 tests it properly.

### Interview questions to practise
- Walk through what happens between a user typing a question and seeing a cited answer.
- How do you stop the model inventing citations, and what do you do if it does?
- How does the system decide to say "I couldn't find this"? What are the failure modes (false refusals, false answers)?
- Why is retrieved text a security risk, and what would you add beyond the system-prompt rule?
- Why is the first request slow, and how would you fix it in production?

### What's left
- Phase 2 evaluation set + baseline; 3 hybrid search + reranking; 4 LangGraph agent + web fallback + router; 5 Graphiti memory; 6 login, deploy, Opik, CI; 7 MCP server (stretch).
- Known issues / shortcuts: Groq retired `llama-3.x` for this account, so the gpt-oss models are used (check availability with the Groq models list if a model 404s). The citation check only recognises the exact `[file, page N]` / `[file, section]` form (full-width `【】` brackets are converted; a model that cites differently gets no citation chips, though the answer text still shows). The refusal relies on the LLM following the prompt, with no similarity-score threshold yet. The first request loads the embedding model (slow). Still no login; Docker/Qdrant server still untested. I removed a stray pasted command line from your `.env` (line 10) that python-dotenv could not parse.
