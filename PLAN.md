# Engram — build plan

Each phase ends with a PROGRESS.md update and a stop for review (see CLAUDE.md).

## Phase 0: Setup and ingestion
- Repo structure, Python environment, `.env.example`, Docker Compose with Qdrant
- Ingestion pipeline: PDF (PyMuPDF), Markdown, web URLs (trafilatura) → clean → chunk → embed → Qdrant
- Every chunk stores metadata: user, workspace, file name, page / section
- Uploads are processed in the background with a status: processing / ready / failed (with reason)
- **Done when:** a folder of sample documents can be ingested with one command, each file reports
  its status, and chunks can be searched from a script

## Phase 1: Basic RAG with citations
- Retrieve top-k chunks → prompt the LLM → answer with inline citations [file, page]
- Says "I couldn't find this" when the context doesn't contain the answer
- Simple FastAPI endpoint `/ask` + minimal Streamlit chat page
- **Done when:** questions about the sample documents get cited answers through the UI

## Phase 2: Evaluation set and baseline
- Build a fixed evaluation corpus (about 50–100 mixed documents: course notes, ML papers, docs pages)
- Generate 150–200 test questions with the RAGAS test-set generator, including multi-document and
  unanswerable questions; save as `eval/golden_set.json`
- **Pranav reviews and fixes the questions by hand** before they are used
- `eval/run_eval.py`: hit rate@5, MRR, faithfulness, answer relevancy, latency, cost
- **Done when:** baseline numbers are recorded in PROGRESS.md and README.md

## Phase 3: Better retrieval
- Hybrid search (BM25 + dense), cross-encoder reranking, chunk-size comparison
- Re-run the evaluation after each change
- **Done when:** a results table compares dense vs. hybrid vs. hybrid + rerank, and the best setup is the default

## Phase 4: Agentic workflow (LangGraph)
- Nodes: route (which workspace / web / small talk) → retrieve → grade documents → rewrite query or
  Tavily web search → generate with citations → grounding check (regenerate if unsupported)
- Implement the agent as three switchable strategies based on papers — Corrective RAG
  (Yan et al., 2024), Self-RAG-style answer critique (Asai et al., 2023) and Adaptive-RAG routing
  (Jeong et al., 2024). Evaluate each on the golden set (quality, latency, cost); cite the papers in the README
- LLM router: classify question difficulty and send easy questions to a small model and hard ones to
  a larger model (both on Groq). Measure cost, latency and quality vs. always using the large model
- Guardrails: refuse when there's no evidence, clearly label web answers, and test against prompt
  injection hidden inside uploaded documents
- **Done when:** comparison tables exist for basic vs. each agent strategy and for router vs. large
  model only, and unanswerable-from-docs questions are handled

## Phase 5: Memory with MCP
- Build our own MCP memory server (official Python MCP SDK) with tools `add_memory`, `search_memory_facts`,
  `forget`, storing per-user facts in Qdrant; the agent connects to it as an MCP client (langchain-mcp-adapters).
  Tool names mirror Graphiti's so Graphiti can replace it later. (Decision 2026-12-08: Graphiti + Neo4j needs
  Docker and many LLM calls, which does not fit the timeline or Groq's free limits; it is saved for another project.)
- Short-term memory: recent turns of the current chat are passed to the agent; long-term memory: facts across sessions
- Agent loads relevant memories before answering and saves new user facts after answering
- Rules for what is worth remembering (no saving every message); memories are per user
- **Done when:** a follow-up in a new session uses facts from an earlier one, with a small with/without-memory evaluation

## Phase 6: Product and deployment
- JWT login, per-user workspaces, file upload from the UI with status, sources panel, streamed answers
- A test proving one user can never retrieve another user's documents or memories
- Opik tracing of every agent step
- Dockerfiles, GitHub Actions CI (tests + small eval run), deploy (Render / Railway + Qdrant Cloud)
- README: architecture diagram, results tables, demo GIF, live link
- **Done when:** the live link works end to end and CI is green

## Phase 7 (stretch): Engram as an MCP server
- Expose `search_notes` and `ask` as MCP tools so Claude Desktop / Cursor can use the knowledge base
- Add DOCX and YouTube transcript ingestion
- **Done when:** Engram works as a tool inside Claude Desktop
