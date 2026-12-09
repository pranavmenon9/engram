"""UI smoke test: drives the sidebar's ingest path with a fake backend (no server, no models).
Why: a bare multi-line `x if c else y` statement once crashed the page right after a successful upload."""
from pathlib import Path

import httpx
from streamlit.testing.v1 import AppTest


class Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def fake_backend(doc):
    def request(method, url, **kw):
        path = url.split("8000", 1)[-1]
        if path == "/me":
            return Resp(200, {"username": "alice", "questions_left": 5})
        if path == "/workspaces":
            return Resp(200, ["notes"])
        if method == "POST" and path.endswith("/documents"):
            return Resp(202, {"id": "d1"})
        if path == "/documents/d1":
            return Resp(200, doc)
        if path.endswith("/documents"):
            return Resp(200, [])
        if path == "/memories":
            return Resp(200, [])
        return Resp(404, {"detail": "unexpected " + path})
    return request


def run_ingest(monkeypatch, doc):
    monkeypatch.setattr(httpx, "request", fake_backend(doc))
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "ui" / "app.py"), default_timeout=20)
    at.session_state["token"], at.session_state["username"] = "t", "alice"
    at.session_state["messages"], at.session_state["session_id"] = [], "s1"
    at.run()
    assert not at.exception
    url_box = [t for t in at.text_input if t.label == "...or a web URL"][0]
    url_box.set_value("https://example.org/page").run()
    [b for b in at.button if b.label == "Ingest"][0].click().run()
    return at


def test_successful_ingest_does_not_crash_the_page(monkeypatch):
    at = run_ingest(monkeypatch, {"status": "ready", "name": "page", "num_chunks": 3, "error": None})
    assert not at.exception


def test_failed_ingest_shows_the_reason(monkeypatch):
    at = run_ingest(monkeypatch, {"status": "failed", "name": "page", "num_chunks": 0, "error": "no text found"})
    assert not at.exception
    assert any("no text found" in e.value for e in at.error)
