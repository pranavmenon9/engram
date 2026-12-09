"""Central settings, read from environment / .env.

Why: every tunable (models, chunk size, DB location) lives in one place so
later phases can swap models or storage without touching pipeline code.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model_small: str = "openai/gpt-oss-20b"
    groq_model_large: str = "openai/gpt-oss-120b"
    tavily_api_key: str = ""      # web fallback is off when empty
    agent_strategy: str = "corrective"  # basic | corrective | self_rag | adaptive | full; chosen in Phase 4
    answer_model: str = "large"   # "small" or "large"; the Phase 4 router will choose per question
    top_k: int = 5
    qdrant_url: str = ""          # empty -> embedded on-disk Qdrant
    qdrant_path: str = "data/qdrant_local"
    qdrant_collection: str = "engram_chunks"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_mode: str = "hybrid_rerank"  # "dense" | "hybrid" | "hybrid_rerank"; best on the golden set (Phase 3)
    reranker_model: str = "BAAI/bge-reranker-base"
    rerank_candidates: int = 10    # fused candidates the reranker re-scores; 10 kept hit@5 at 0.941 and halved latency (Phase 6)
    chunk_size: int = 1000        # characters
    chunk_overlap: int = 150
    memory_enabled: bool = True   # long-term memory (MCP memory server) + chat history
    memory_qdrant_path: str = "data/qdrant_memory"  # separate folder: embedded Qdrant allows one process per folder
    memory_collection: str = "engram_memories"
    memory_update_threshold: float = 0.78    # BGE-small: changed facts score 0.81-0.93, distinct related facts 0.68-0.73
    memory_duplicate_threshold: float = 0.97  # ...and this similar means "already known"
    jwt_secret: str = ""          # signs login tokens; set a long random value in .env for any real use
    jwt_expire_minutes: int = 60 * 24
    daily_question_limit: int = 20  # questions per user per day (UTC); protects the shared free Groq budget; 0 = off
    sqlite_path: str = "data/engram.db"
    upload_dir: str = "data/uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
