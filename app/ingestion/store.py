"""Qdrant vector store wrapper.

Data isolation lives here: every point carries user_id + workspace in its
payload, and `search` REQUIRES both, always adding them as a filter. There is
no code path that searches without a user_id.
"""
import atexit
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.ingestion.chunker import Chunk

_NS = uuid.UUID("6f1c2f0e-3b5e-4c55-9d7e-0a1b2c3d4e5f")


def make_client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url)
    return QdrantClient(path=s.qdrant_path)  # embedded mode, no Docker needed


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int):
        self.client, self.collection, self.dim = client, collection, dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
            )
        # Indexes make the isolation filters fast on a real server (ignored in embedded mode).
        for field in ("user_id", "workspace", "doc_id"):
            self.client.create_payload_index(
                self.collection, field, models.PayloadSchemaType.KEYWORD
            )

    def delete_document(self, doc_id: str) -> None:
        """Remove old chunks first so re-ingesting a file never creates duplicates."""
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(
                    key="doc_id", match=models.MatchValue(value=doc_id))])
            ),
        )

    def add_chunks(self, *, user_id: str, workspace: str, doc_id: str, file_name: str,
                   chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(_NS, f"{doc_id}:{c.index}")),
                vector=v,
                payload={
                    "user_id": user_id, "workspace": workspace, "doc_id": doc_id,
                    "file_name": file_name, "page": c.page, "section": c.section,
                    "chunk_index": c.index, "text": c.text,
                },
            )
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 128):
            self.client.upsert(self.collection, points=points[i:i + 128])

    def search(self, *, user_id: str, workspace: str, query_vector: list[float],
               top_k: int = 5) -> list[dict]:
        if not user_id or not workspace:
            raise ValueError("user_id and workspace are required for every search")
        flt = models.Filter(must=[
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="workspace", match=models.MatchValue(value=workspace)),
        ])
        res = self.client.query_points(
            self.collection, query=query_vector, query_filter=flt, limit=top_k, with_payload=True
        )
        return [{"score": p.score, "chunk_id": str(p.id), **p.payload} for p in res.points]


@lru_cache
def get_store() -> VectorStore:
    from app.ingestion.embedder import get_embedder

    client = make_client()
    atexit.register(client.close)  # avoids a noisy error from embedded Qdrant at interpreter exit
    return VectorStore(client, get_settings().qdrant_collection, get_embedder().dim)
