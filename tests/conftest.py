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
