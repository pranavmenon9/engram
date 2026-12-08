"""SQLite registry of uploaded documents and their processing status.

Why SQLite: zero setup, and the status must survive a server restart. Status
flow: processing -> ready | failed (with a human-readable reason).
"""
import sqlite3
import threading
import hashlib
from datetime import datetime, timezone

PROCESSING, READY, FAILED = "processing", "ready", "failed"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, user_id TEXT NOT NULL, workspace TEXT NOT NULL,
    name TEXT NOT NULL, source TEXT NOT NULL,      -- file path or URL
    status TEXT NOT NULL, error TEXT, num_chunks INTEGER DEFAULT 0,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
)"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentRegistry:
    def __init__(self, path: str):
        if path != ":memory:":
            import os
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # One shared connection guarded by a lock: background threads also write status.
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute(_SCHEMA)
            self.conn.commit()

    @staticmethod
    def make_id(user_id: str, workspace: str, name: str) -> str:
        """Stable id: the same file name in the same user+workspace always maps to the same
        document, so re-ingesting REPLACES the old version instead of adding a copy."""
        return hashlib.sha256("|".join([user_id, workspace, name]).encode()).hexdigest()[:32]

    def create(self, user_id: str, workspace: str, name: str, source: str) -> str:
        doc_id = self.make_id(user_id, workspace, name)
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                (doc_id, user_id, workspace, name, source, PROCESSING, None, 0, _now(), _now()))
            self.conn.commit()
        return doc_id

    def _update(self, doc_id: str, **fields) -> None:
        fields["updated_at"] = _now()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.lock:
            self.conn.execute(f"UPDATE documents SET {cols} WHERE id=?", (*fields.values(), doc_id))
            self.conn.commit()

    def mark_ready(self, doc_id: str, num_chunks: int) -> None:
        self._update(doc_id, status=READY, num_chunks=num_chunks, error=None)

    def mark_failed(self, doc_id: str, reason: str) -> None:
        self._update(doc_id, status=FAILED, error=reason)

    def fail_interrupted(self) -> int:
        """Called at startup: background tasks live in server memory, so anything still
        'processing' when we boot was killed by a restart and would otherwise stay stuck forever."""
        with self.lock:
            cur = self.conn.execute(
                "UPDATE documents SET status=?, error=?, updated_at=? WHERE status=?",
                (FAILED, "interrupted by restart", _now(), PROCESSING))
            self.conn.commit()
        return cur.rowcount

    def get(self, doc_id: str, user_id: str) -> dict | None:
        """user_id is required so one user can never read another's document status."""
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM documents WHERE id=? AND user_id=?", (doc_id, user_id)).fetchone()
        return dict(row) if row else None

    def list(self, user_id: str, workspace: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM documents WHERE user_id=?", [user_id]
        if workspace:
            q, args = q + " AND workspace=?", args + [workspace]
        with self.lock:
            rows = self.conn.execute(q + " ORDER BY created_at", args).fetchall()
        return [dict(r) for r in rows]

    def workspaces(self, user_id: str) -> "list[str]":
        with self.lock:
            rows = self.conn.execute(
                "SELECT DISTINCT workspace FROM documents WHERE user_id=? ORDER BY workspace", (user_id,)).fetchall()
        return [r[0] for r in rows]

    def delete(self, doc_id: str, user_id: str) -> bool:
        """Only the owner can delete; returns False if there was nothing of theirs to delete."""
        with self.lock:
            cur = self.conn.execute("DELETE FROM documents WHERE id=? AND user_id=?", (doc_id, user_id))
            self.conn.commit()
        return cur.rowcount > 0


_registry: DocumentRegistry | None = None


def get_registry() -> DocumentRegistry:
    global _registry
    if _registry is None:
        from app.config import get_settings
        _registry = DocumentRegistry(get_settings().sqlite_path)
    return _registry
