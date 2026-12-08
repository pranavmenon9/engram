"""Client side of the memory MCP server, used by the agent.

MCP clients are asynchronous, but the rest of the app (the agent graph, the API handlers) is
synchronous. So the connection lives in ONE long-lived task on a private background event loop, and
`call()` hands each request to that loop and waits for the answer. One task owns the session for
its whole life because the MCP library's connection must be opened and closed by the same task.

The tools come through langchain-mcp-adapters (`load_mcp_tools`) as ordinary LangChain tools, but
we call them from our own code and never give them to the language model. That is deliberate: the
model must not be able to choose which user's memory it reads or writes (see server.py).

If the memory server cannot start or a call fails, `MemoryUnavailable` is raised and callers carry on
without memory instead of failing the user's question.
"""
import asyncio
import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from app.config import get_settings

ROOT = Path(__file__).resolve().parents[2]


class MemoryUnavailable(Exception):
    pass


def stdio_session_factory():
    """Start `python -m app.memory.server` as a child process and talk to it over stdio."""
    client = MultiServerMCPClient({"memory": {
        "transport": "stdio", "command": sys.executable, "args": ["-m", "app.memory.server"],
        "cwd": str(ROOT), "env": dict(os.environ)}})  # cwd: so the server finds .env
    return lambda: client.session("memory")


def _parse(raw) -> dict:
    """Tool results arrive as text (or a list of content blocks) holding JSON."""
    if isinstance(raw, tuple):
        raw = raw[0]
    if isinstance(raw, list):
        raw = "".join(b.get("text", "") if isinstance(b, dict) else getattr(b, "text", str(b)) for b in raw)
    try:
        out = json.loads(raw)
    except (TypeError, ValueError) as e:
        raise MemoryUnavailable(f"unreadable reply from the memory server: {str(raw)[:120]}") from e
    if not isinstance(out, dict):
        raise MemoryUnavailable("unexpected reply from the memory server")
    return out


class MemoryClient:
    def __init__(self, session_factory, startup_timeout: float = 180.0, call_timeout: float = 60.0):
        self._factory, self._startup_timeout, self._call_timeout = session_factory, startup_timeout, call_timeout
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="memory-mcp").start()
        self._ready, self._error, self._tools = threading.Event(), None, {}
        self._stop: asyncio.Event | None = None
        self._start_lock, self._started = threading.Lock(), False

    async def _lifetime(self) -> None:
        self._stop = asyncio.Event()
        try:
            async with self._factory() as session:
                self._tools = {t.name: t for t in await load_mcp_tools(session)}
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # startup or connection failure: remember it and report it
            self._error = e
            self._ready.set()

    def start(self) -> None:
        with self._start_lock:
            if not self._started:
                self._started = True
                asyncio.run_coroutine_threadsafe(self._lifetime(), self._loop)
        if not self._ready.wait(self._startup_timeout):
            raise MemoryUnavailable("memory server did not start in time")
        if self._error:
            raise MemoryUnavailable(f"memory server unavailable: {self._error}")

    def call(self, tool: str, **args) -> dict:
        self.start()
        if tool not in self._tools:
            raise MemoryUnavailable(f"memory server has no tool {tool!r}")
        future = asyncio.run_coroutine_threadsafe(self._tools[tool].ainvoke(args), self._loop)
        try:
            return _parse(future.result(timeout=self._call_timeout))
        except MemoryUnavailable:
            raise
        except Exception as e:
            raise MemoryUnavailable(f"memory call failed: {e}") from e

    # -- the operations the app needs -------------------------------------------------------
    def add(self, user_id: str, text: str) -> dict:
        return self.call("add_memory", user_id=user_id, text=text)

    def search(self, user_id: str, query: str, limit: int = 5) -> list[dict]:
        return self.call("search_memory_facts", user_id=user_id, query=query, limit=limit)["memories"]

    def list(self, user_id: str) -> list[dict]:
        return self.call("get_memories", user_id=user_id)["memories"]

    def delete(self, user_id: str, memory_id: str) -> bool:
        return bool(self.call("delete_memory", user_id=user_id, memory_id=memory_id)["deleted"])

    def clear(self, user_id: str) -> int:
        return int(self.call("clear_memory", user_id=user_id)["deleted"])

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)


@lru_cache
def get_memory_client() -> MemoryClient | None:
    """The app-wide client, or None when memory is switched off (MEMORY_ENABLED=false)."""
    if not get_settings().memory_enabled:
        return None
    return MemoryClient(stdio_session_factory())
