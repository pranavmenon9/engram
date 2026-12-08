"""API-level tests for sessions and memory, including that users cannot see each other's data."""
import pytest
from fastapi.testclient import TestClient
from mcp.shared.memory import create_connected_server_and_client_session
from qdrant_client import QdrantClient

from app.agent.graph import AgentDeps
from app.api import main as api
from app.memory.client import MemoryClient
from app.memory.extract import EXTRACT
from app.memory.history import ChatHistory
from app.memory.server import build_server
from app.memory.store import MemoryStore
from app.rag.retrieval import Retriever
from tests.test_memory import VecEmbedder
from tests.test_rag import FakeLLM, loaded  # noqa: F401  (loaded is a fixture)


class ApiLLM:
    """Answers questions, rewrites follow-ups, and extracts facts - chosen by the prompt."""
    def __init__(self):
        self.condense_inputs, self.answer_prompts = [], []

    def complete(self, system, user):
        if system == EXTRACT:
            return '{"facts": ["User lives in Pune"]}'
        if "Rewrite the user's latest message" in system:
            self.condense_inputs.append(user)
            return "what is overfitting"
        self.answer_prompts.append(user)
        return "Noise [ml.md, Overfitting]."


@pytest.fixture
def env(loaded, store, embedder, monkeypatch):  # noqa: F811
    llm = ApiLLM()
    client = MemoryClient(lambda: create_connected_server_and_client_session(
        build_server(MemoryStore(QdrantClient(":memory:"), "m", VecEmbedder(), 0.85, 0.97))),
        startup_timeout=30, call_timeout=30)
    deps = AgentDeps(Retriever(store, embedder, "dense"), {"small": llm, "large": llm}, memory=client)
    history = ChatHistory(":memory:")
    monkeypatch.setattr(api, "get_agent_deps", lambda: deps)
    monkeypatch.setattr(api, "get_history", lambda: history)
    monkeypatch.setattr(api, "get_memory_client", lambda: client)
    monkeypatch.setattr(api, "get_llm_for", lambda size: llm)
    yield TestClient(api.app), llm, client
    client.close()


def ask(c, user, question, session="s1", strategy="basic"):
    r = c.post("/ask", headers={"X-User-Id": user}, json={
        "question": question, "workspace": "w1", "session_id": session, "strategy": strategy})
    assert r.status_code == 200, r.text
    return r.json()


def test_a_fact_from_one_message_is_remembered_for_the_next_session(env):
    c, llm, _ = env
    ask(c, "alice", "I live in Pune and I am studying overfitting")  # background learning runs after reply
    assert [m["text"] for m in c.get("/memories", headers={"X-User-Id": "alice"}).json()] == ["User lives in Pune"]
    res = ask(c, "alice", "what is overfitting", session="a-new-session")
    assert res["memories_used"] == ["User lives in Pune"]
    assert "User lives in Pune" in llm.answer_prompts[-1]


def test_memories_are_private_to_each_user(env):
    c, _, _ = env
    ask(c, "alice", "I live in Pune and I am studying overfitting")
    assert c.get("/memories", headers={"X-User-Id": "bob"}).json() == []
    assert ask(c, "bob", "what is overfitting")["memories_used"] == []
    alice_id = c.get("/memories", headers={"X-User-Id": "alice"}).json()[0]["id"]
    assert c.delete(f"/memories/{alice_id}", headers={"X-User-Id": "bob"}).status_code == 404
    assert c.delete("/memories", headers={"X-User-Id": "bob"}).json() == {"deleted": 0}
    assert len(c.get("/memories", headers={"X-User-Id": "alice"}).json()) == 1


def test_user_can_delete_and_clear_their_memories(env):
    c, _, _ = env
    h = {"X-User-Id": "alice"}
    ask(c, "alice", "I live in Pune and I am studying overfitting")
    mid = c.get("/memories", headers=h).json()[0]["id"]
    assert c.delete(f"/memories/{mid}", headers=h).json() == {"deleted": True}
    assert c.get("/memories", headers=h).json() == []


def test_questions_about_documents_do_not_create_memories(env):
    c, _, _ = env
    ask(c, "alice", "what is overfitting")  # no "I / my": fails the cheap gate, no LLM extraction
    assert c.get("/memories", headers={"X-User-Id": "alice"}).json() == []


def test_follow_up_uses_the_chat_history_of_the_same_session_only(env):
    c, llm, _ = env
    ask(c, "alice", "what is overfitting", session="s1")
    ask(c, "alice", "and how do I avoid it?", session="s1")
    assert len(llm.condense_inputs) == 1 and "what is overfitting" in llm.condense_inputs[0]
    ask(c, "alice", "and how do I avoid it?", session="s2")  # different session: nothing to rewrite from
    ask(c, "bob", "and how do I avoid it?", session="s1")    # same session id, different user
    assert len(llm.condense_inputs) == 1


def test_asking_works_when_memory_is_switched_off(env, monkeypatch):
    c, _, _ = env
    monkeypatch.setattr(api, "get_memory_client", lambda: None)
    monkeypatch.setattr(api.get_settings(), "memory_enabled", False)
    assert ask(c, "alice", "what is overfitting")["found"]
    assert c.get("/memories", headers={"X-User-Id": "alice"}).status_code == 404
