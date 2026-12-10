"""Login, tokens, and - the most important test of the project - that two real users, logged in
through the API, can never see each other's documents, answers, memories or chat history."""
import time

import jwt
import pytest
from fastapi.testclient import TestClient
from mcp.shared.memory import create_connected_server_and_client_session
from qdrant_client import QdrantClient

from app import auth
from app.agent.graph import AgentDeps
from app.api import main as api
from app.auth import UserStore, check_password, create_token, hash_password
from app.memory.client import MemoryClient
from app.memory.history import ChatHistory
from app.memory.server import build_server
from app.memory.store import MemoryStore
from app.rag.retrieval import Retriever
from tests.test_api_memory import ApiLLM
from tests.test_memory import VecEmbedder


# ---- passwords and tokens -----------------------------------------------------------------
def test_password_is_hashed_salted_and_checked():
    h = hash_password("correct horse")
    assert "correct horse" not in h and h != hash_password("correct horse")  # random salt
    assert check_password("correct horse", h) and not check_password("wrong", h)


def test_signup_rules_and_duplicate_username():
    users = UserStore(":memory:")
    users.create("Alice", "longenough1")
    with pytest.raises(ValueError, match="taken"):
        users.create("alice", "longenough1")           # usernames are case-insensitive
    with pytest.raises(ValueError, match="Password"):
        users.create("bob", "short")
    with pytest.raises(ValueError, match="Username"):
        users.create("b o b!", "longenough1")


def test_login_checks_password_and_rate_limits():
    users = UserStore(":memory:")
    uid = users.create("alice", "longenough1")
    assert users.login("ALICE", "longenough1") == uid
    assert users.login("alice", "nope") is None and users.login("nobody", "x") is None
    for _ in range(auth.MAX_FAILED - 1):  # one failure already counted above
        users.login("alice", "nope")
    with pytest.raises(PermissionError):
        users.login("alice", "longenough1")            # even the right password waits


def test_token_is_rejected_when_forged_expired_or_unsigned():
    good = create_token("alice")
    assert auth.current_user("Bearer " + good) == "alice"
    forged = jwt.encode({"sub": "alice", "exp": int(time.time()) + 600}, "another-secret", algorithm="HS256")
    expired = jwt.encode({"sub": "alice", "exp": int(time.time()) - 5}, auth._secret(), algorithm="HS256")
    unsigned = jwt.encode({"sub": "alice", "exp": int(time.time()) + 600}, None, algorithm="none")
    for bad in (forged, expired, unsigned, "garbage", ""):
        with pytest.raises(auth.HTTPException) as e:
            auth.current_user("Bearer " + bad)
        assert e.value.status_code == 401
    with pytest.raises(auth.HTTPException):
        auth.current_user(None)


# ---- the API ------------------------------------------------------------------------------
@pytest.fixture
def app_env(monkeypatch, tmp_path, registry, store, embedder):
    llm = ApiLLM()
    mem = MemoryClient(lambda: create_connected_server_and_client_session(build_server(
        MemoryStore(QdrantClient(":memory:"), "m", VecEmbedder(), 0.85, 0.97))), startup_timeout=30, call_timeout=30)
    deps = AgentDeps(Retriever(store, embedder, "dense"), {"small": llm, "large": llm}, memory=mem)
    history = ChatHistory(":memory:")
    for name, value in (("get_registry", registry), ("get_store", store), ("get_embedder", embedder),
                        ("get_history", history), ("get_users", UserStore(":memory:"))):
        monkeypatch.setattr(api, name, (lambda v: lambda: v)(value))
    monkeypatch.setattr(api, "get_agent_deps", lambda: deps)
    monkeypatch.setattr(api, "get_memory_client", lambda: mem)
    monkeypatch.setattr(api, "get_llm_for", lambda size: llm)
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "upload_dir", str(tmp_path))
    yield TestClient(api.app), llm
    mem.close()


def signup(c, name):
    r = c.post("/auth/signup", json={"username": name, "password": "password-" + name})
    assert r.status_code == 201, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


def test_routes_need_a_login(app_env):
    c, _ = app_env
    for method, url in (("get", "/memories"), ("get", "/workspaces"), ("get", "/me"),
                        ("post", "/ask"), ("get", "/workspaces/w/documents"), ("delete", "/memories")):
        assert getattr(c, method)(url).status_code == 401, url
    # the old placeholder header no longer identifies anybody
    assert c.get("/memories", headers={"X-User-Id": "alice"}).status_code == 401


def test_signup_then_login_flow(app_env):
    c, _ = app_env
    signup(c, "alice")
    assert c.post("/auth/signup", json={"username": "alice", "password": "password-alice"}).status_code == 400
    assert c.post("/auth/login", json={"username": "alice", "password": "bad-password"}).status_code == 401
    r = c.post("/auth/login", json={"username": "Alice", "password": "password-alice"})
    assert r.status_code == 200 and c.get("/me", headers={"Authorization": "Bearer " + r.json()["access_token"]}).json()["username"] == "alice"


def test_token_for_a_deleted_account_is_rejected_by_me(app_env):
    """A still-valid token whose account is gone (database reset) must send the user back to login."""
    c, _ = app_env
    ghost = create_token("no-such-user-id")
    assert c.get("/me", headers={"Authorization": "Bearer " + ghost}).status_code == 401


def test_two_logged_in_users_never_see_each_others_data(app_env):
    c, llm = app_env
    alice, bob = signup(c, "alice"), signup(c, "bob")
    # alice uploads a document and tells the assistant something about herself
    up = c.post("/workspaces/notes/documents", headers=alice,
                files={"file": ("ml.md", b"# Overfitting\nOverfitting means memorising noise in training data.")})
    doc_id = up.json()["id"]
    for _ in range(100):
        if c.get(f"/documents/{doc_id}", headers=alice).json()["status"] != "processing":
            break
        time.sleep(0.05)
    asked = c.post("/ask", headers=alice, json={"question": "I live in Pune. what is overfitting", "workspace": "notes",
                                                "session_id": "s1", "strategy": "basic"}).json()
    assert asked["found"] and asked["citations"]

    # documents: bob cannot read, list, ask about, or delete them
    assert c.get(f"/documents/{doc_id}", headers=bob).status_code == 404
    assert c.get("/workspaces/notes/documents", headers=bob).json() == []
    assert c.get("/workspaces", headers=bob).json() == [] and c.get("/workspaces", headers=alice).json() == ["notes"]
    answer = c.post("/ask", headers=bob, json={"question": "what is overfitting", "workspace": "notes", "strategy": "basic"}).json()
    assert not answer["found"] and answer["citations"] == []
    assert c.delete(f"/documents/{doc_id}", headers=bob).status_code == 404
    assert c.get(f"/documents/{doc_id}", headers=alice).status_code == 200

    # memories: bob sees none, uses none, and cannot delete or clear alice's
    mems = c.get("/memories", headers=alice).json()
    assert [m["text"] for m in mems] == ["User lives in Pune"]
    assert c.get("/memories", headers=bob).json() == [] and answer["memories_used"] == []
    assert c.delete(f"/memories/{mems[0]['id']}", headers=bob).status_code == 404
    assert c.delete("/memories", headers=bob).json() == {"deleted": 0}
    assert len(c.get("/memories", headers=alice).json()) == 1

    # chat history: bob reusing alice's session id gets no rewriting from her turns
    before = len(llm.condense_inputs)
    c.post("/ask", headers=alice, json={"question": "and how to avoid it?", "workspace": "notes", "session_id": "s1", "strategy": "basic"})
    assert len(llm.condense_inputs) == before + 1
    c.post("/ask", headers=bob, json={"question": "and how to avoid it?", "workspace": "notes", "session_id": "s1", "strategy": "basic"})
    assert len(llm.condense_inputs) == before + 1


def test_alice_can_delete_her_document(app_env):
    c, _ = app_env
    alice = signup(c, "alice")
    doc_id = c.post("/workspaces/w/documents", headers=alice, files={"file": ("a.md", b"# A\nhello world text")}).json()["id"]
    assert c.delete(f"/documents/{doc_id}", headers=alice).json() == {"deleted": True}
    assert c.get(f"/documents/{doc_id}", headers=alice).status_code == 404


def test_workspace_name_cannot_escape_the_upload_folder(app_env):
    c, _ = app_env
    alice = signup(c, "alice")
    r = c.post("/workspaces/..%2F..%2Fx/documents", headers=alice, files={"file": ("a.md", b"x")})
    assert r.status_code in (400, 404)
    assert c.post("/workspaces/../documents", headers=alice, files={"file": ("a.md", b"x")}).status_code in (400, 404)


# ---- daily question cap ---------------------------------------------------------------------
def test_daily_limit_counts_per_user_and_zero_means_off():
    users = UserStore(":memory:")
    assert [users.use_question("a", 2) for _ in range(3)] == [True, True, False]
    assert users.questions_left("a", 2) == 0
    assert users.use_question("b", 2)            # another user has their own count
    assert users.questions_left("b", 2) == 1
    assert all(users.use_question("a", 0) for _ in range(5)) and users.questions_left("a", 0) is None


def test_ask_returns_429_after_the_daily_limit(app_env, monkeypatch):
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "daily_question_limit", 2)
    c, _ = app_env
    alice, bob = signup(c, "alice"), signup(c, "bob")
    body = {"question": "what is overfitting", "workspace": "notes", "strategy": "basic"}
    assert c.get("/me", headers=alice).json()["questions_left"] == 2
    assert [c.post("/ask", headers=alice, json=body).status_code for _ in range(3)] == [200, 200, 429]
    assert c.get("/me", headers=alice).json()["questions_left"] == 0
    assert c.post("/ask", headers=bob, json=body).status_code == 200   # one user's cap never blocks another


def test_groq_rate_limit_becomes_a_clear_503(app_env, monkeypatch):
    c, _ = app_env
    alice = signup(c, "alice")

    def boom(*a, **k):
        raise RuntimeError("Error code: 429 - rate limit reached")
    monkeypatch.setattr(api, "run_agent", boom)
    r = c.post("/ask", headers=alice, json={"question": "hi", "workspace": "w"})
    assert r.status_code == 503 and "quota" in r.json()["detail"]
