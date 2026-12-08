"""Short-term memory: the recent turns of one chat session, kept in SQLite.

Why: without it every question is answered alone, so a follow-up like "and the second one?" is
meaningless. The agent uses the last few turns only to rewrite a follow-up into a standalone
question (see the `contextualize` step in app/agent/graph.py), so history never has to be pasted into
every prompt. Turns are stored per (user_id, session_id), and reading needs both, so one user
cannot read another user's chat.
"""
import os
import sqlite3
import threading
from datetime import datetime, timezone
from functools import lru_cache

from app.config import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
    role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL
)"""


class ChatHistory:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute(_SCHEMA)
            self.conn.commit()

    def add(self, user_id: str, session_id: str, role: str, content: str) -> None:
        if not user_id or not session_id:
            raise ValueError("user_id and session_id are required")
        with self.lock:
            self.conn.execute("INSERT INTO chat_turns (user_id, session_id, role, content, created_at) "
                              "VALUES (?, ?, ?, ?, ?)",
                              (user_id, session_id, role, content[:4000],
                               datetime.now(timezone.utc).isoformat(timespec="seconds")))
            self.conn.commit()

    def recent(self, user_id: str, session_id: str, limit: int = 6) -> list[dict]:
        """The last `limit` messages of this session, oldest first."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT role, content FROM chat_turns WHERE user_id = ? AND session_id = ? "
                "ORDER BY id DESC LIMIT ?", (user_id, session_id, limit)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def clear_session(self, user_id: str, session_id: str) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM chat_turns WHERE user_id = ? AND session_id = ?",
                              (user_id, session_id))
            self.conn.commit()


@lru_cache
def get_history() -> ChatHistory:
    return ChatHistory(get_settings().sqlite_path)
