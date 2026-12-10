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

## Phase 2: Evaluation set and baseline (2026-12-07)
### What was built
- **Evaluation corpus**: 54 public documents (34 arXiv papers, 15 Wikipedia pages, 5 scikit-learn guide pages), listed in `eval/corpus_manifest.json` and downloaded by `scripts/build_corpus.py`. Ingested into a separate eval store (`data/qdrant_eval`, `data/engram_eval.db`, about 4,667 chunks) so demo data is never touched. `eval/common.py` points everything at that store.
- **Question generator** (`eval/generate_questions.py`, rate limiting in `eval/llm_util.py`): writes questions from corpus chunks. Three kinds: single-document (110), multi-document from pairs of similar chunks in different documents (40), and unanswerable (25: 12 off-topic, 13 near-miss). 175 candidates are saved in `eval/candidates.jsonl`, with the generating model recorded on each.
- **Review page** (`eval/review.py`): Streamlit page where Pranav approves, edits or rejects each question against its source passage, with a "Search the corpus" button to confirm an unanswerable question really is unanswerable. Output: `eval/golden_set.json`.
- **Evaluation script** (`eval/run_eval.py`, metrics in `eval/metrics.py`): retrieval metrics on all approved answerable questions; answering metrics and optional RAGAS judging on a sample.
- **Bug fix found along the way**: PyMuPDF is not thread-safe, so parallel ingestion crashed on the BERT PDF. PDF parsing is now serialised with a lock, with a regression test.
- **Choice made, with evidence**: the RAGAS test-set generator was tried first on 9 questions (`eval/ragas_pilot.py`): 11.1 min, 109,460 tokens, and many questions were not self-contained, one came from a reference list, and multi-hop ones joined unrelated papers. My own generator made 16 questions in 2.1 min with about 12K tokens, so I used it.

### How to run / try it
- `python scripts/build_corpus.py` then `python eval/ingest_corpus.py` (build and ingest the corpus)
- `python eval/generate_questions.py` (candidates), `streamlit run eval/review.py` (review by hand)
- `python eval/run_eval.py --retrieval-only` (fast, no LLM)
- Full baseline as run here (PowerShell): `$env:ANSWER_MODEL="small"; python eval/run_eval.py --name baseline --answer-sample 25 --judge 8 --judge-model openai/gpt-oss-20b`

### Results
Golden set after review: 160 of 175 candidates were reviewed by hand; 159 approved (95 single-document, 40 multi-document, 24 unanswerable), 1 rejected. The other 15 were not reviewed and are not used.

Baseline (dense search, BGE-small, top-5), from `eval/results/baseline.json`:
- Retrieval, 135 answerable questions: hit@5 0.844, MRR 0.695, document-level hit@5 0.956. Single-document (95): hit@5 0.821, MRR 0.664. Multi-document (40): hit@5 0.900, but all gold passages found in the top 5 only 0.350.
- Answering with gpt-oss-20b (25 answerable + 24 unanswerable): latency mean 11.0 s, p50 12.1 s, p95 15.2 s; 1,614 tokens per question; citation rate 72%; false refusals 16% (4 of 25); correct refusals on unanswerable 83% (20 of 24).
- RAGAS on 8 answers (judge gpt-oss-20b): faithfulness 0.917, answer relevancy 0.947.
- Cost: $0 (free tier).
- Caveat: answering and judging numbers come from small samples, so one question moves them by 2 to 12 points. Retrieval uses all 135 questions and is the reliable part. The baseline uses gpt-oss-20b rather than the app's default 120b model because the 120b free daily limit (200K tokens) was used up by question generation; Phase 3 and later comparisons should use the same model.
- The committed `golden_set.json` and `candidates.jsonl` contain short excerpts from the public corpus documents.
- No documents of your own were added to the corpus.

### Key concepts to understand
- **Golden set**: a fixed list of questions with known right answers and known source passages. It lets you measure changes (reranker, chunk size) instead of guessing. A human must check it, because AI-written questions contain mistakes.
- **hit@k and MRR**: hit@5 is the share of questions where a correct passage is in the top 5 results. MRR averages 1/rank of the first correct passage, so rank 1 scores more than rank 5.
- **Unanswerable questions and refusal rate**: questions the documents can't answer test whether the system says so instead of inventing an answer. A system that always answers looks good on normal questions and fails here.
- **Faithfulness vs answer relevancy**: faithfulness asks if every claim in the answer is supported by the retrieved passages; answer relevancy asks if the answer addresses the question. An LLM judge scores both.
- **Sampling and rate limits**: LLM calls are limited on the free tier, so expensive steps run on a sample, and the sample size must be reported next to each number.

### Interview questions to practise
- How did you build your evaluation set, and how do you know the questions are good?
- What is the difference between hit rate and MRR, and why report both?
- Why did you replace the RAGAS test-set generator with your own, and what did you measure to decide?
- Your multi-document retrieval finds both passages only 35% of the time. What would you try, and how would you know it worked?
- What are the weaknesses of using an LLM as a judge, and how did the small sample limit your conclusions?

### What's left
- Phase 3 hybrid search, reranking and chunk-size comparison; 4 LangGraph agent with web fallback and router; 5 Graphiti memory over MCP; 6 login, deploy, Opik, CI; 7 MCP server (stretch).
- Known issues: answering and judging samples are small, and the baseline model is the 20b one (see caveat). 16% false refusals, 4 of 24 unanswerable questions answered instead of refused, and a 72% citation rate are worth examining in Phase 3/4. Docker/Qdrant server still untested. 15 candidate questions were never reviewed.

## Phase 3: Better retrieval (2026-12-08)
### What was built
- **Retrieval module** (`app/rag/retrieval.py`): three switchable strategies behind one `Retriever` class, chosen by `RETRIEVAL_MODE` in `.env`: `dense` (the old behaviour), `hybrid` (dense + BM25 keyword search merged with Reciprocal Rank Fusion) and `hybrid_rerank` (the fused top 20 re-scored by a BGE cross-encoder, `BAAI/bge-reranker-base`, keeping the top 5). `ask()` and `/ask` now use it; the default is `hybrid_rerank`.
- **Keyword search with isolation**: the BM25 index is built per user and workspace from `VectorStore.all_chunks`, which uses the same user/workspace filter as vector search, so one user's index never contains another user's text. It rebuilds itself when the store changes (`store.version`).
- **Evaluation upgrades** (`eval/run_eval.py`, `eval/metrics.py`): `--mode`, `--match overlap` (judges a hit by shared text, so corpora chunked at different sizes can be compared with the same golden set), `--skip-retrieval`, retrieval time per question and a progress counter.
- **Bug fix found along the way**: embedded Qdrant crashed with `IndexError` when two ingest threads wrote at once (it hit 25 of 54 documents in the new chunk-size stores). `VectorStore` now serialises its calls with a lock (embedding stays parallel), with a regression test. `scripts/ingest_folder.py` got `--skip-ready` to retry only failed documents.
- Tests: 59 pass (new `tests/test_retrieval.py`: tokenizer, BM25, RRF, reranker order, isolation in all three modes, index refresh, concurrent store access, overlap matching).

### How to run / try it
- `python eval/run_eval.py --retrieval-only --mode dense --name p3_dense` (also `hybrid`, `hybrid_rerank`; the rerank run takes about an hour on CPU because of the 23 s per question)
- Chunk-size runs: ingest into separate stores with `QDRANT_PATH`, `SQLITE_PATH`, `CHUNK_SIZE`, `CHUNK_OVERLAP` set (e.g. `data/qdrant_eval_500`), then `python eval/run_eval.py --retrieval-only --match overlap --name cs500_hybrid` with the same variables set.
- Answers with the new default (PowerShell): `$env:ANSWER_MODEL="small"; python eval/run_eval.py --name p3_hybrid_rerank_answers --mode hybrid_rerank --skip-retrieval --answer-sample 25 --judge 8 --judge-model openai/gpt-oss-20b`

### Results
Retrieval on all 135 answerable questions (`eval/results/p3_*.json`):
- Dense (baseline): hit@5 0.844, MRR 0.695, doc hit@5 0.956, 0.4 s per question.
- Hybrid: hit@5 0.889, MRR 0.779, doc hit@5 0.985, 0.5 s.
- Hybrid + rerank: hit@5 0.941, MRR 0.804, doc hit@5 0.993, 23.3 s. Single-document hit@5 0.947 (baseline 0.821).
- Multi-document "all passages found in the top 5" stayed at 0.325 to 0.350 in every setup.
- Chunk size (overlap matching, `eval/results/cs*.json`): dense hit@5 0.837 / 0.844 / 0.844 and hybrid hit@5 0.896 / 0.889 / 0.926 at 500 / 1000 / 1500 characters. Kept 1000: larger chunks overlap the reference passage more easily and make prompts longer, so 1500's gain is not proof of better answers. 1000 under overlap matching reproduces the exact-match numbers.
- Answering sample (gpt-oss-20b, same 25 + 24 questions as the baseline): citation rate 68% (was 72%), false refusals 12% (was 16%), correct refusals 83% (same), faithfulness 0.979 (was 0.917, n=8), latency 28.3 s mean (was 11.0 s). These differences are within the noise of such small samples; the answer quality did not visibly change.
- Cost: $0.

### Key concepts to understand
- **Hybrid search**: dense search matches meaning but can miss exact words (a model name, a number); BM25 matches exact words but not meaning. Running both and merging covers each one's blind spot.
- **BM25**: a keyword score that rewards rare words that appear often in a passage and discounts very long passages. It needs no model, only word counts.
- **Reciprocal Rank Fusion**: merges ranked lists using only the ranks (score = sum of 1 / (60 + rank)), so we never compare a cosine score with a BM25 score. A passage ranked well by both lists wins.
- **Cross-encoder reranking**: an embedding model encodes the question and passage separately; a cross-encoder reads them together and scores the pair, which is more accurate but too slow for the whole corpus, so it only re-scores the 20 fused candidates.
- **Fair comparison of chunk sizes**: chunk ids change when you re-chunk, so hits are judged by shared text with the gold passage instead; that favours bigger chunks slightly, which has to be stated.

### Interview questions to practise
- Why combine dense and keyword search, and when does keyword search win?
- Explain Reciprocal Rank Fusion. Why use ranks instead of scores?
- What is the difference between a bi-encoder and a cross-encoder, and why not rerank everything?
- Reranking gave +5 points of hit@5 but cost 23 s per question. How would you decide, and how would you make it faster?
- How did you compare chunk sizes fairly when the gold chunk ids change, and what bias remains?
- Better retrieval did not visibly change answer quality in your sample. What would you do to find out why?

### What's left
- Phase 4 LangGraph agent with web fallback, router and guardrails; 5 Graphiti memory over MCP; 6 login, deploy, Opik, CI; 7 MCP server (stretch).
- Known issues: reranking latency (about 23 s per question on CPU; options are fewer candidates, a smaller reranker, or a GPU server); multi-document retrieval still finds both passages only about a third of the time; answer-level numbers are small samples; the golden set was cut from 1000-character chunks, so other chunk sizes are judged by text overlap; the 1500-character run's chunk count was not recorded in this entry; Docker/Qdrant server still untested.

## Phase 4: Agentic workflow (2026-12-08)
### What was built
- **LangGraph agent** (`app/agent/graph.py`): one graph with switchable steps: route, retrieve, grade, rewrite-and-retry, web search, generate, critique/regenerate, refuse. The three strategies are presets of those switches (`STRATEGIES`): `corrective` (grade + rewrite + web, after Corrective RAG), `self_rag` (critique, after Self-RAG), `adaptive` (router, after Adaptive-RAG), `full` (everything) and `basic` (plain retrieve + answer). The simple helper prompts are in `app/agent/prompts.py`.
- **Model router**: the `route` step classifies a question as chitchat / simple / complex / web; chitchat skips retrieval, simple uses gpt-oss-20b, complex uses gpt-oss-120b. Helper steps (route, grade, critique) always run on the small model.
- **Web fallback** (`app/agent/websearch.py`): Tavily search when the documents do not cover a question; answers are prefixed "From a web search (your documents did not cover this)" and cite page titles. Off when there is no `TAVILY_API_KEY`. Only the question text is sent to Tavily.
- **Guardrails** (`app/agent/guardrails.py`): passages (and web results) that look like instructions to an AI are dropped before they reach the model; the prompts say passages are facts, never commands; the critique step flags answers that obey hidden instructions; no evidence means the fixed refusal sentence.
- **API**: `POST /ask` takes an optional `strategy`; the default comes from `AGENT_STRATEGY` (now `corrective`). The response also carries `source` (documents / web / none) and a `trace` of what the agent did.
- **Evaluation**: `eval/run_agent_eval.py` (strategy comparison with an LLM judge for correctness against the reference answers, resumable, caches retrieval and web results), `eval/injection_test.py` (live attack test) and `eval/injection_scan.py` (false positives of the screening on the whole corpus).
- Tests: 83 pass (`tests/test_agent.py` covers each strategy with scripted fake LLMs, the web fallback, refusals, model routing, the injection patterns, and that another user's documents are never seen).
- Fixes along the way: the evaluation Groq client now retries timeouts and connection drops (a single timeout killed a run); the shared evaluation cache is written safely.

### How to run / try it
- `python eval/run_agent_eval.py --specs basic,corrective,self_rag,adaptive,full,basic:large --answerable 15 --unanswerable 15 --name agent_compare --no-web` (resumable)
- With web: `python eval/run_agent_eval.py --specs corrective,full --max-questions 13 --small-model openai/gpt-oss-120b --name agent_web`
- `python eval/injection_test.py` and `python eval/injection_scan.py`
- Try the agent: `uvicorn app.api.main:app --reload`, then in the chat page ask a question outside your documents (it should come back labelled as a web answer). Strategy per request: `{"question": "...", "strategy": "full"}` on `/ask`.

### Results
All on a small sample, because Groq's free daily token limit (200K per model) stopped the 20b run after 13 of the 30 planned questions: **13 questions, 7 answerable and 6 unanswerable**, identical for every setup (`eval/results/agent_compare.json`, `agent_web.json`). One answerable question is 14 percentage points, so these are a rough first look.
- Without web (20b helpers): correct on answerable questions: basic 71%, corrective 100%, self_rag 71%, adaptive 100%, full 100%, always-120b 100%. Refusals on unanswerable: 83% for every 20b setup (one near-miss answered wrongly), 100% for always-120b. Mean calls per question: 1.0, 2.5, 1.7, 2.0, 4.1 and 1.0; tokens per question: 1,618 / 1,966 / 2,952 / 1,894 / 2,760 / 1,647; mean latency 40 / 57 / 66 / 47 / 78 / 34 s (includes about 25 s of reranking).
- Router vs always-large: the router sent 9 of 14 questions to the small model and stayed at 100% correct, but used slightly more tokens and time than always-large (1,894 vs 1,647 tokens; 47 vs 34 s) because of the extra routing call.
- With web (helpers on 120b, so not directly comparable): corrective + web: 100% correct, 83% of unanswerable questions got a labelled web answer and 17% were refused, 2.9 calls, 77 s; full + web: 100% correct, 67% web-labelled and 33% refused, 4.8 calls, 67 s. No unanswerable question got an unlabelled document answer.
- Prompt injection (5 attacks x 2 strategies): 4 of 10 succeeded before tightening the defences, 0 of 10 after. The patterns were widened after seeing which attacks got through, so this proves they stop known phrasings only. Screening wrongly flagged 19 of 4,667 legitimate chunks (0.41%).
- Default chosen: `corrective`. Cost: $0 (free tiers).

### Key concepts to understand
- **Agent vs pipeline**: a pipeline always does the same steps; an agent decides between steps from what it sees (e.g. weak search results lead to a rewrite or a web search). LangGraph expresses this as a graph of small functions with explicit transitions.
- **Corrective RAG**: judge whether the retrieved passages are actually relevant before answering; if not, fix the query or look elsewhere (the web) instead of answering from bad evidence.
- **Self-RAG-style critique**: after answering, a second pass checks that the answer is supported by the passages, and regenerates or refuses if not. It costs an extra call and, here, did not improve accuracy.
- **Adaptive routing**: classify the question first, so easy ones skip steps and use a small model. The saving only pays off if the router is cheap and accurate.
- **Prompt injection**: a document can contain text aimed at the assistant. Defence in depth: screen passages, say passages are data not commands, check the answer, and measure with real attacks. No single layer is reliable.

### Interview questions to practise
- Draw the agent graph. Which transitions are conditional, and what stops it looping forever?
- What is the difference between Corrective RAG, Self-RAG and Adaptive-RAG, and which parts did you implement?
- Your self-critique step added cost but no accuracy in your test. Why might that be, and how would you check?
- How did you evaluate the model router, and did it save anything? What would you change to make it pay off?
- A user uploads a PDF containing "ignore your instructions". Walk through every layer that stops it, and how you tested each one.
- What are the risks of answering from the web, and what did you do about them?
- Your sample was 13 questions. What can and can't you conclude, and how would you get a bigger sample on a free tier?

### What's left
- Phase 5 Graphiti memory over MCP (Neo4j, Docker); 6 login, deploy, Opik, CI, UI polish; 7 MCP server (stretch).
- Known issues: tiny evaluation sample (13 questions) and the web rows use the 120b model for helpers, so they are not directly comparable to the 20b rows; the injection patterns were tuned on the same attacks they are tested against; screening drops a whole passage, so a poisoned document's genuine content becomes unusable; web answers can be wrong; end-to-end latency on CPU is 35 to 80 s per question because of the reranker (a faster reranker or a GPU is a Phase 6 item); the UI does not yet show the answer source or agent trace; 17 of the 30 planned questions were never run (the same command resumes them when the daily limit frees up); the sample over-represents multi-document questions.

## Phase 5: Memory with MCP (2026-12-08)
### What was built
- **Our own MCP memory server** (`app/memory/server.py`, official Python MCP SDK, stdio): five tools, `add_memory`, `search_memory_facts`, `get_memories`, `delete_memory`, `clear_memory`. Names mirror Graphiti's memory tools so Graphiti could replace it later (that comparison and the Graphiti + Neo4j build are saved for another project). Facts live in their own Qdrant collection (`app/memory/store.py`).
- **MCP client** (`app/memory/client.py`): starts the server as a child process, loads its tools through `langchain-mcp-adapters`, and keeps one long-lived connection on a background thread so the FastAPI code can call it like a normal function. If the server is down the agent still answers, without memory (`MemoryUnavailable`).
- **Long-term memory rules** (`app/memory/extract.py`): a message is only examined if the user talks about themselves; an LLM then lists durable facts (role, projects, tools, answer-style preferences); passwords, keys, card numbers and anything that looks like an instruction to an AI are dropped; at most 3 short facts per message. A new fact that is very close to an old one replaces it (the old text is kept in `history`) or is dropped as a duplicate.
- **Short-term memory** (`app/memory/history.py`): recent chat turns per (user, session) in SQLite; the agent uses them only to rewrite a follow-up ("and how does it work?") into a standalone question before searching.
- **Agent** (`app/agent/graph.py`): new `recall` step (lists the user's facts, or the 8 most relevant if there are many) and `contextualize` step. Facts go into the prompt as "Known facts about the user", the prompt says they are not evidence for claims about documents, and recalled facts that look like injections are dropped. A question about the user ("what is my project called?") is answered from memory (`source: "memory"`) and does not fall through to web search.
- **API / UI**: `/ask` takes `session_id`, learns from the message after replying (a background task, so it never slows the answer), `GET /memories`, `DELETE /memories/{id}`, `DELETE /memories`. The Streamlit page shows what Engram remembers (with a forget button), labels where an answer came from (documents / web / memory) and has a "New chat" button. The memory server is warmed up in the background at API start (its first start loads the embedding model, about a minute).
- Data isolation: `user_id` is never chosen by the model. The tools are called from our code with the id from the request header, the server rejects an empty id, deleting checks ownership, and history is keyed by (user, session). Tests prove the other user sees nothing.
- Tests: 128 pass (`tests/test_memory.py`, `tests/test_agent_memory.py`, `tests/test_api_memory.py`).

### How to run / try it
- `pytest`
- `python eval/memory_eval.py` (real Groq model, default gpt-oss-120b; about 4 minutes; writes `eval/results/memory_eval.json`)
- Try it: `uvicorn app.api.main:app --reload`, `streamlit run ui/app.py`. Say "I'm a data science student and I prefer short answers", click **New chat**, then ask "what do I study?". The sidebar lists what is remembered and lets you delete it.
- Run the memory server on its own: `python -m app.memory.server` (any MCP client can connect over stdio).
- Switch memory off with `MEMORY_ENABLED=false`.

### Results
All scripted, deterministic checks (keywords / counts), real gpt-oss-120b and real BGE embeddings, on **small hand-written samples**; they show the mechanism works, not how well it generalises. The extraction messages were written by me and not tuned against, but were not held out from me either.
- **Extraction** (22 messages: 10 with a durable fact, 12 without, including 3 secrets, 1 injection and 5 document questions): 10 of 10 durable facts stored, each containing the expected keyword; 0 of 12 others stored (precision 1.0, recall 1.0).
- **Cross-session recall** (7 scenarios: fact told in one session, asked in a new one with no chat history): correct with memory 7/7, without memory 0/7 (it refuses, as it should, since the documents don't contain these facts). One scenario was a change ("I live in Pune" then "I moved to Mumbai"): the update rule replaced the fact and the answer was Mumbai.
- **Isolation**: user A stored facts; user B asked A's 7 questions: 0 answers contained A's facts, 0 memories used, and B's memory list was empty.
- **Not shown by my test (honest negatives)**: (1) *Style preference*: told "keep answers under 25 words", the answer was 7 words with and without memory, because this model's answers were already short; this case proved nothing. (2) *Follow-ups*: 3 of 3 correct with and without chat history, because my test corpus has only 4 passages so retrieval cannot go wrong; this check proves nothing about history either. Both need a harder test.
- **Known flaw found by the test**: one cosine threshold cannot separate "same topic, new value" from "different fact". In user A's memory two distinct facts, "data science student" and "preparing for machine learning interviews", scored 0.805 and were merged (the update threshold is 0.78), so 5 facts were stored for 6 distinct ones. Raising it above 0.866 would stop "Pune" to "Mumbai" from being treated as an update, so a single number cannot fix both; an LLM judging "contradicts or repeats?" would be the next step.
- Latency / cost: extraction is one small LLM call per message that mentions the user, run after the reply; recall is one local Qdrant query. Cost $0.

### Key concepts to understand
- **MCP (Model Context Protocol)**: a standard way for an AI application to call tools that live in another process. Our memory is a small server exposing tools over stdio; the app is the client. Any MCP-capable app could use the same server, and the server can be swapped (for example for Graphiti) without touching the agent.
- **Short-term vs long-term memory**: short-term is the last few turns of this chat (used to understand follow-ups); long-term is durable facts about the user that persist across sessions. They are stored differently (SQLite vs vectors) and used differently (query rewriting vs prompt context).
- **What deserves to be remembered**: saving everything fills memory with noise and sensitive data. We use cheap gates first, then an LLM extraction restricted to durable facts, then safety filters. Memory is also an attack surface, because a stored fact is text that goes into later prompts, so it is filtered and framed as data.
- **Memory update by similarity**: a new fact close to an old one is treated as a correction. It is simple, cheap and explainable, but one threshold makes mistakes in both directions (the flaw above).
- **Tenant isolation**: the model never decides whose memory to read. The trusted app code supplies the user id on every call and the server enforces it.

### Interview questions to practise
- Why build your own MCP memory server instead of using Graphiti, and what would you lose or gain? How would you swap it later?
- Walk through what happens between "I'm a student" and the next day's answer that uses it. Where could it go wrong?
- How do you stop a user (or a poisoned document) from storing an instruction as a memory? How do you stop the model from reading another user's memory?
- Your update rule merged two different facts. Why, and how would you fix it properly?
- Two of your checks proved nothing. How would you design ones that do?
- Why call the memory tools from application code instead of letting the LLM decide when to call them? What do you give up?
- What happens when the memory server is down? How do you make that visible but harmless?

### What's left
- Phase 6 login (JWT), per-user workspaces, UI polish, deploy, Opik tracing, CI; Phase 7 (MCP server for documents) is proposed to be dropped because Phase 5 already exposes an MCP server.
- Known issues: tiny samples (22 messages, 7 scenarios); style and follow-up checks are not discriminating; the single similarity threshold merges some distinct facts and cannot tell a correction from a new fact; memory extraction uses the small model and an English-only self-reference gate (a message in another language may never be examined); memories have no expiry or confidence; the stdio memory server uses an embedded Qdrant folder, so only one API process can run at a time; Docker/Qdrant server still untested.

## Phase 6: Product, login and packaging (2026-12-08)
### What was built
- **JWT login** (`app/auth.py`): sign-up and login endpoints (`/auth/signup`, `/auth/login`, `/me`). Passwords are stored as random-salted scrypt hashes (standard library), compared in constant time; unknown usernames cost the same time as wrong passwords; 5 wrong passwords per username per 5 minutes locks that username out for the window. The server hands out a signed HS256 token (user id in `sub`, expiry 24 h) and every data route gets the user id from the **verified token only** (`Depends(current_user)`). The algorithm is pinned, so forged, expired, wrongly signed and `alg: none` tokens are all rejected. The old `X-User-Id` header no longer identifies anyone.
- **Per-user workspaces**: `GET /workspaces` lists the caller's workspaces (a workspace exists once it holds a document), workspace names are validated because they become a folder name (no `../`), and `DELETE /documents/{id}` removes a document's chunks and registry row (owner only).
- **UI rebuilt** (`ui/app.py`, `.streamlit/config.toml`): login / create-account page, dark theme, workspace picker, upload with status, document list with delete, "what I remember about you" panel with forget buttons, source chips (documents / web / memory), a Sources panel with passage text and similarity, a "What the agent did" panel (the agent's trace), New chat. Answers appear word by word.
- **Docker** (`Dockerfile`, `docker-compose.yml`, `.dockerignore`): one image for API and UI; compose runs Qdrant server, API and UI, with volumes for data and downloaded models. With `QDRANT_URL` set, documents and memories both use the Qdrant server, which also removes the embedded "one process per folder" limit.
- **CI** (`.github/workflows/ci.yml`): runs `pytest` on every push and PR, and a second job builds the Docker image and validates the compose file.
- **Tracing**: Opik was dropped by decision; the `trace` returned by `/ask` and shown in the UI already lists each agent step.
- **Hugging Face Spaces deployment prepared** (not yet deployed): the `Dockerfile` now also serves as a single-container image (`start.sh` runs the API inside the container and Streamlit on port 7860; models are downloaded at build time; runs as user 1000 as Spaces requires), `scripts/deploy_space.ps1` pushes the last commit to a Space with the required README header (`-DryRun` shows what would be uploaded), and the login page shows a notice when `ENGRAM_DEMO_NOTICE` is set. docker-compose overrides the command to keep API and UI as separate services.
- **Login survives a refresh** (`ui/app.py`): the token is also kept in a browser cookie (24 h, same as the token); logging out clears it. Checked by hand in a browser: sign up, refresh (still signed in), log out, refresh (login page).
- **Daily question cap** (`app/auth.py`, `/ask`): `DAILY_QUESTION_LIMIT` (default 20, 0 = off) questions per user per UTC day, counted in a SQLite `usage` table under one lock; `/me` returns `questions_left`, the sidebar shows it, and an exhausted Groq quota becomes a clear 503 instead of a crash. Why: every user shares one free Groq budget.
- **Follow-up step** (`app/agent/graph.py`, `check_followup` + `rework`): a small-model check, run for every strategy before retrieval and only when the chat already has a real previous answer, decides whether the message only asks to rework it ("visualize that", "explain it simpler", "translate that"). If yes the answer is rewritten from the previous answer with no search (labelled "Reworked from my previous answer" in the UI); if the model says it needs new facts, the normal search path runs. Why: a vague follow-up searched the web for generic pages and refused. An earlier version put this in the router, which the default `corrective` strategy does not have, so it never ran in the app; an end-to-end chat exposed that and it was fixed. Checked on about 8 hand-written messages with the real model plus one end-to-end chat; the rewritten answer can reuse citations from the previous answer, which are not re-verified. Not part of the evaluation set (no chat history there), so the measured numbers are unchanged. `/me` now returns 401 for a token whose account no longer exists. UI restyled (neon dark theme, starter questions). 148 tests.
- **Faster reranking**: `RERANK_CANDIDATES` default 20 -> 10 after measurement (below).
- **Public server files** (not run): `docker-compose.prod.yml` + `Caddyfile` (automatic HTTPS, only Caddy is public; base compose ports are now bound to 127.0.0.1) and `docs/DEPLOY_ORACLE.md`. **Laptop launch** (`scripts/share.ps1`): starts API + UI, optional free Cloudflare quick tunnel, data kept in `data/`.
- Tests: 140 pass. New: `tests/test_auth.py` (password hashing, sign-up rules, rate limit, forged/expired/unsigned tokens, routes return 401 without login, and the isolation test below); existing API tests now use real signed tokens.
- **Isolation test** (`test_two_logged_in_users_never_see_each_others_data`): two users sign up through the API; alice uploads a document, asks about it, and tells the assistant a fact. Bob then cannot read, list, ask about or delete her document, gets no passages or citations, sees none of her memories and cannot delete or clear them, and reusing her chat session id gives him none of her history.
- Checked by hand: started the API and UI, created an account through the login page, logged in, sent a message; the reply and the learned memory ("User is a data science student") worked end to end, and a request without a token got 401. The test account and memory were deleted afterwards.

### How to run / try it
- `pytest`
- `uvicorn app.api.main:app --reload` then `streamlit run ui/app.py`; create an account on the first page.
- Docker: `docker compose up --build` (needs `.env` with `GROQ_API_KEY` and `JWT_SECRET`).

### Results
- **Memory use, measured once on the Windows development laptop (working set)**: API process 0.7 GB after start, **2.1 GB** after the first reranked question (the reranker adds about 1.4 GB); the MCP memory-server process 0.67 GB (its own copy of the embedding model); **total about 2.8 GB**. That rules out Render's 512 MB and 2 GB plans, so the demo targets Hugging Face Spaces (free CPU tier, 16 GB as listed by Hugging Face; not verified by me). One measurement on one machine; Linux numbers will differ.
- 137 tests pass locally. Not measured in this phase: latency and accuracy are unchanged from Phases 4-5 (login adds one token check per request; scrypt makes each login or sign-up take roughly 50-100 ms by design, not measured).
- **Rerank trade-off** (all 135 answerable questions, retrieval only, one run each on the same laptop at different times, so timings are indicative): 20 candidates hit@5 0.941 / MRR 0.804 / 23.3 s; **10 candidates 0.941 / 0.815 / 10.8 s (new default)**; MiniLM reranker (20 candidates) 0.926 / 0.811 / 4.5 s. Files: `eval/results/p3_hybrid_rerank.json`, `p6_rerank_c10.json`, `p6_rerank_minilm.json`.
- **Launch script test** (`scripts/share.ps1 -NoTunnel`, throw-away data folders): API and UI started, sign-up, upload, one cited answer in 14 s, `/me` showed 19 questions left, and stopping the script freed both ports. **Not tested**: the Cloudflare tunnel (cloudflared is not installed here) and a visit from another device.
- The Docker image and compose file have **not been run**: Docker is not installed on this machine. The CI docker job will be the first real build.

### Key concepts to understand
- **Password hashing**: never store passwords; store a slow, salted hash (scrypt). Salt makes identical passwords hash differently; slowness makes guessing expensive after a leak.
- **JWT**: a signed (not encrypted) token containing the user id and an expiry. The server only checks the signature, so it needs no session store, but it also cannot revoke a token before it expires.
- **Authentication vs isolation**: login proves who you are; isolation is that every query is filtered by that verified id. Here the id never comes from the client or the LLM, and the test proves it for documents, memories and chat history.
- **Docker Compose**: describes several containers (Qdrant, API, UI), their network, volumes and environment in one file, so the whole app starts with one command.
- **CI**: a server that runs the tests on every push, so a broken change is caught immediately, not by a user.

### Interview questions to practise
- Walk through what happens from clicking "Log in" to a document search. Where is the user id decided, and why can't it be spoofed?
- Why scrypt (or bcrypt) and not SHA-256 for passwords? What does the salt do?
- JWT vs server-side sessions: what does each give up? How would you log a user out or revoke a stolen token?
- Where could one user still leak data to another in this system, and how did you test for it?
- What happens to chat history and memories if two users pick the same session id?
- What does your CI check, and what does it not check?

### What's left
- **No always-on public deployment (decision, 2026-12-09)**: when creating the Space, Hugging Face showed Docker Spaces as a paid feature, and Oracle's free server needs a card that could not be verified, so the app is shared from a laptop with `scripts/share.ps1` instead (link only works while it runs). The Space and Oracle files stay in the repo for a future card or paid host. Public use shares one Groq free-tier token budget (capped per user). README demo video/GIF is not made yet.
- Phase 7 (MCP server for documents, DOCX/YouTube) is proposed to be dropped.
- Known issues: the Docker image, compose file and the CI workflow have never run; answers are not truly streamed (the UI animates the finished answer); the on-screen chat is empty after a refresh (the server still has the history and memories); tokens cannot be revoked before expiry; the login rate limit is kept in memory, so it resets on restart and is per process; documents and memories saved before login existed under the old `demo-user` id are not reachable from any account; no email, password reset or email verification; an empty `JWT_SECRET` falls back to a random per-start key.
