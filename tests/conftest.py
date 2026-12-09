import hashlib
import re

import pytest
from qdrant_client import QdrantClient

from app.ingestion.status import DocumentRegistry
from app.ingestion.store import VectorStore


class FakeEmbedder:
    """Bag-of-words hashing into 64 dims: deterministic, instant, and similar texts
    get similar vectors - enough to test the pipeline without downloading BGE."""
    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def store(embedder):
    return VectorStore(QdrantClient(":memory:"), "test", embedder.dim)


@pytest.fixture
def registry():
    return DocumentRegistry(":memory:")


def auth(user_id: str) -> dict:
    """Request headers for a logged-in user (a real signed token, same as the API issues)."""
    from app.auth import create_token
    return {"Authorization": "Bearer " + create_token(user_id)}


@pytest.fixture(autouse=True)
def fresh_user_store(monkeypatch):
    """Every test gets its own empty user store. Without this the daily question cap (and any
    accounts) would be shared between tests through the real SQLite file."""
    from app.api import main as api
    from app.auth import UserStore
    store = UserStore(":memory:")
    monkeypatch.setattr(api, "get_users", lambda: store)
