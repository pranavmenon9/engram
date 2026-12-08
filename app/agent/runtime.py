"""Builds the agent's real dependencies (retriever, Groq models, web search) once per process."""
from functools import lru_cache

from app.agent.graph import AgentDeps
from app.agent.websearch import get_web_search
from app.memory.client import get_memory_client
from app.rag.llm import get_llm_for
from app.rag.retrieval import get_retriever


@lru_cache
def get_agent_deps() -> AgentDeps:
    return AgentDeps(retriever=get_retriever(),
                     llms={"small": get_llm_for("small"), "large": get_llm_for("large")},
                     web=get_web_search(), memory=get_memory_client())
