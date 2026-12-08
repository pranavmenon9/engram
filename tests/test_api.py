import time

import pytest
from fastapi.testclient import TestClient

from app.api import main as api
from tests.conftest import auth


@pytest.fixture
def client(monkeypatch, tmp_path, registry, store, embedder):
    monkeypatch.setattr(api, "get_registry", lambda: registry)
    monkeypatch.setattr(api, "get_store", lambda: store)
    monkeypatch.setattr(api, "get_embedder", lambda: embedder)
    from app.config import get_settings
    monkeypatch.setattr(get_settings(), "upload_dir", str(tmp_path))
    return TestClient(api.app)


def _wait(client, doc_id, user):
    for _ in range(50):
        d = client.get(f"/documents/{doc_id}", headers=auth(user)).json()
        if d["status"] != "processing":
            return d
        time.sleep(0.05)
    raise AssertionError("still processing")


def test_upload_returns_processing_then_ready(client):
    r = client.post("/workspaces/w1/documents", headers=auth("alice"),
                    files={"file": ("n.md", b"# Hi\nhello there world")})
    assert r.status_code == 202 and r.json()["status"] == "processing"
    assert _wait(client, r.json()["id"], "alice")["status"] == "ready"


def test_bad_upload_reports_failed_with_reason(client):
    r = client.post("/workspaces/w1/documents", headers=auth("alice"),
                    files={"file": ("x.exe", b"zzz")})
    d = _wait(client, r.json()["id"], "alice")
    assert d["status"] == "failed" and "Unsupported" in d["error"]


def test_other_user_cannot_see_document(client):
    r = client.post("/workspaces/w1/documents", headers=auth("alice"),
                    files={"file": ("n.md", b"# Hi\ntext")})
    assert client.get(f"/documents/{r.json()['id']}", headers=auth("bob")).status_code == 404


def test_requires_exactly_one_source(client):
    assert client.post("/workspaces/w1/documents", headers=auth("alice")).status_code == 400


def test_startup_fails_stuck_documents(registry, monkeypatch):
    monkeypatch.setattr(api, "get_registry", lambda: registry)
    doc_id = registry.create("alice", "w1", "x.md", "x.md")
    with TestClient(api.app):  # entering the context runs the startup hook
        pass
    assert registry.get(doc_id, "alice")["error"] == "interrupted by restart"


def test_reupload_same_filename_replaces(client, store, embedder):
    h = auth("alice")
    ids = []
    for _ in range(2):
        r = client.post("/workspaces/w1/documents", headers=h,
                        files={"file": ("n.md", b"# Hi\nunique searchable words")})
        ids.append(r.json()["id"])
        _wait(client, ids[-1], "alice")
    assert ids[0] == ids[1]
    hits = store.search(user_id="alice", workspace="w1",
                        query_vector=embedder.embed_query("searchable"), top_k=10)
    assert len(hits) == 1
