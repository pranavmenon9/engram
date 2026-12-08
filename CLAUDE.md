# Engram — project rules for Claude Code

Engram is a multi-user agentic RAG knowledge assistant with MCP memory. (An engram is the trace a
memory leaves in the brain.) Users upload documents (PDF, Markdown, web URLs; later DOCX and
YouTube) into workspaces and ask questions; answers cite their sources, fall back to web search
when the documents don't cover the question, and the assistant remembers each user across
sessions. The full plan is in PLAN.md.

The owner (Pranav) is a CS / Data Science student learning LLMs, RAG, agents and MCP through this
project. Claude Code writes the code; Pranav must be able to understand and explain every part of
it in interviews. Write code and explanations with that in mind.

## How we work: one phase at a time

1. Work on ONE phase of PLAN.md at a time. Never start the next phase on your own.
2. At the end of each phase:
   - make sure everything in that phase's "Done when" list is true, and that tests pass;
   - append the phase update to PROGRESS.md (format below);
   - commit with a clear message, e.g. `Phase 2: evaluation set and baseline metrics`;
   - then STOP and show the phase update in chat, and wait for Pranav to say "continue".
3. If a decision is needed (a library choice, a paid API, a trade-off), ask Pranav instead of
   guessing, and give a recommendation with one line of reasoning.

## Phase update format (append to PROGRESS.md)

```
## Phase N: <name> (<date>)
### What was built
- plain-language bullets, with the main files involved
### How to run / try it
- exact commands
### Results
- real measured numbers only (or "not measured in this phase")
### Key concepts to understand
- 3-5 concepts used in this phase, each explained in 2-3 simple sentences
### Interview questions to practise
- 3-5 questions an interviewer could ask about this phase
### What's left
- remaining phases in one line each, and any known issues or shortcuts taken
```

## Hard rules

- Git: NEVER add `Co-Authored-By`, `Claude-Session`, or any Claude/AI attribution lines to commit
  messages or PR descriptions. Commits are authored by Pranav only.
- Never invent metrics. Every number in README.md or PROGRESS.md must come from a script in the repo
  that Pranav can re-run.
- Never commit secrets. Keys live in `.env` (git-ignored); keep `.env.example` up to date.
- Keep it free to run: local embeddings, free-tier APIs. Ask before adding anything paid.
- The development laptop has no GPU: everything must run on CPU (the LLM runs on Groq).
- Data isolation: a user must never be able to retrieve another user's documents or memories.
- Write tests (pytest) for each phase's core logic and API endpoints.
- Prefer simple, readable code over clever code. Add short docstrings explaining *why*, not *what*.
- Keep README.md current: what the project does, architecture diagram, how to run, results tables.

## Tech stack (agreed)

- Python 3.11 (conda env "engram"), FastAPI backend, Streamlit frontend
- LLM: Groq (free tier), a small and a large model, behind config so they can be swapped
- Embeddings: sentence-transformers (BGE, local); reranker: BGE cross-encoder (local)
- Vector DB: Qdrant (Docker); keyword search: BM25
- Agent: LangGraph; web fallback: Tavily (free tier)
- Memory: our own MCP memory server (Python MCP SDK, facts in Qdrant), connected via langchain-mcp-adapters
  (Graphiti + Neo4j was considered and kept for a later project)
- Evaluation: RAGAS + own retrieval metrics; tracing: Opik
- Docker Compose, GitHub Actions CI, pytest
