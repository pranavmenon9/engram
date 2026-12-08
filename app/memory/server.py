"""Our own MCP memory server.

    python -m app.memory.server        # speaks MCP over stdio; the app starts it for you

MCP (Model Context Protocol) is a standard way for an AI application to call tools that live in a
separate program. Here the tool provider is the memory store, so the agent never touches the
database directly and the store could be replaced (for example by Graphiti) without changing the
agent. Tool names mirror Graphiti's (`add_memory`, `search_memory_facts`) for that reason.

Security note: `user_id` is an argument of every tool, but it is never chosen by the language
model. The application code that calls these tools fills it in from the logged-in user, so a
prompt-injected model cannot read or write another user's memories. The server also checks it on
every call and deleting requires the memory to belong to that user.
Tools return plain JSON objects (never bare lists) so every MCP client can parse them the same way.
"""
from mcp.server.fastmcp import FastMCP

from app.config import get_settings
from app.memory.store import MemoryStore


def build_server(store: MemoryStore) -> FastMCP:
    mcp = FastMCP("engram-memory")

    @mcp.tool()
    def add_memory(user_id: str, text: str) -> dict:
        """Store one durable fact about the user (one short sentence). Similar older facts are
        replaced, exact repeats are ignored. Returns the status: added, updated or duplicate."""
        return store.add(user_id, text)

    @mcp.tool()
    def search_memory_facts(user_id: str, query: str, limit: int = 5) -> dict:
        """Find the user's stored facts most related to the query."""
        return {"memories": store.search(user_id, query, limit)}

    @mcp.tool()
    def get_memories(user_id: str) -> dict:
        """List everything stored about the user, newest first."""
        return {"memories": store.list(user_id)}

    @mcp.tool()
    def delete_memory(user_id: str, memory_id: str) -> dict:
        """Delete one memory (only works if it belongs to this user)."""
        return {"deleted": store.delete(user_id, memory_id)}

    @mcp.tool()
    def clear_memory(user_id: str) -> dict:
        """Delete every memory of this user (the right to be forgotten)."""
        return {"deleted": store.clear(user_id)}

    return mcp


def make_store() -> MemoryStore:
    from qdrant_client import QdrantClient

    from app.ingestion.embedder import get_embedder

    s = get_settings()
    client = QdrantClient(url=s.qdrant_url) if s.qdrant_url else QdrantClient(path=s.memory_qdrant_path)
    return MemoryStore(client, s.memory_collection, get_embedder(), s.memory_update_threshold,
                       s.memory_duplicate_threshold)


def main() -> None:
    build_server(make_store()).run("stdio")


if __name__ == "__main__":
    main()
