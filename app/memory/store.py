"""Long-term memory store: short facts about a user, kept in Qdrant.

Why this design:
- A memory is one short sentence ("User is preparing for data science interviews"), embedded so
  it can be found by meaning later. Qdrant is already in the stack, so no new service is needed.
- Isolation: every read and write takes a user_id and filters on it, the same rule as for documents.
  Deleting a memory first checks that it belongs to the caller, so guessing an id does nothing.
- Changing facts: a new fact that is very similar to an old one REPLACES it (the old text is kept
  in `history`), so "I live in Pune" followed by "I moved to Mumbai" does not leave two answers.
  Nearly identical facts are not stored twice. This is a simple rule, much weaker than Graphiti's
  full timeline of facts, and the README says so.
"""
import threading
import uuid
from datetime import datetime, timezone

from qdrant_client import models

MAX_FACT_CHARS = 300
MAX_HISTORY = 5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, client, collection: str, embedder, update_threshold: float = 0.78,
                 duplicate_threshold: float = 0.97):
        self.client, self.collection, self.embedder = client, collection, embedder
        self.update_threshold, self.duplicate_threshold = update_threshold, duplicate_threshold
        self._lock = threading.RLock()  # embedded Qdrant is not safe for concurrent use
        if not client.collection_exists(collection):
            client.create_collection(collection, vectors_config=models.VectorParams(
                size=embedder.dim, distance=models.Distance.COSINE))

    @staticmethod
    def _owner(user_id: str) -> models.Filter:
        if not user_id or not user_id.strip():
            raise ValueError("user_id is required")
        return models.Filter(must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))])

    @staticmethod
    def _view(point_id, payload: dict, score: float | None = None) -> dict:
        out = {"id": str(point_id), "text": payload["text"], "updated_at": payload["updated_at"]}
        if score is not None:
            out["score"] = round(float(score), 4)
        return out

    def add(self, user_id: str, text: str) -> dict:
        """Returns {"status": "added" | "updated" | "duplicate", "id", "text"}."""
        flt = self._owner(user_id)
        text = " ".join(text.split())
        if not text:
            raise ValueError("memory text is empty")
        if len(text) > MAX_FACT_CHARS:
            raise ValueError(f"memory text is longer than {MAX_FACT_CHARS} characters")
        vector = self.embedder.embed_documents([text])[0]
        with self._lock:
            near = self.client.query_points(self.collection, query=vector, query_filter=flt,
                                            limit=1, with_payload=True).points
            if near and near[0].score >= self.update_threshold:
                old = near[0]
                if old.score >= self.duplicate_threshold:
                    self.client.set_payload(self.collection, {"updated_at": _now()}, points=[old.id])
                    return {"status": "duplicate", "id": str(old.id), "text": old.payload["text"]}
                history = ([old.payload["text"]] + old.payload.get("history", []))[:MAX_HISTORY]
                payload = {**old.payload, "text": text, "updated_at": _now(), "history": history}
                self.client.upsert(self.collection, points=[models.PointStruct(
                    id=old.id, vector=vector, payload=payload)])
                return {"status": "updated", "id": str(old.id), "text": text}
            point_id = str(uuid.uuid4())
            now = _now()
            self.client.upsert(self.collection, points=[models.PointStruct(
                id=point_id, vector=vector, payload={"user_id": user_id, "text": text,
                                                     "created_at": now, "updated_at": now, "history": []})])
        return {"status": "added", "id": point_id, "text": text}

    def search(self, user_id: str, query: str, limit: int = 5) -> list[dict]:
        flt = self._owner(user_id)
        vector = self.embedder.embed_query(query)
        with self._lock:
            res = self.client.query_points(self.collection, query=vector, query_filter=flt,
                                           limit=max(1, min(limit, 20)), with_payload=True)
        return [self._view(p.id, p.payload, p.score) for p in res.points]

    def list(self, user_id: str) -> list[dict]:
        """All of one user's memories, newest first."""
        flt, out, offset = self._owner(user_id), [], None
        while True:
            with self._lock:
                points, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256,
                                                    offset=offset, with_payload=True)
            out += [self._view(p.id, p.payload) for p in points]
            if offset is None:
                return sorted(out, key=lambda m: m["updated_at"], reverse=True)

    def delete(self, user_id: str, memory_id: str) -> bool:
        """Delete one memory, but only if it belongs to this user."""
        self._owner(user_id)
        with self._lock:
            try:
                found = self.client.retrieve(self.collection, ids=[memory_id], with_payload=True)
            except Exception:  # malformed id
                return False
            if not found or found[0].payload.get("user_id") != user_id:
                return False
            self.client.delete(self.collection, points_selector=models.PointIdsList(points=[memory_id]))
        return True

    def clear(self, user_id: str) -> int:
        """Delete everything this user has stored. Returns how many memories were removed."""
        flt = self._owner(user_id)
        n = len(self.list(user_id))
        with self._lock:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt))
        return n
