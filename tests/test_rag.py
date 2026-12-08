import pytest
from fastapi.testclient import TestClient

from app.api import main as api
from tests.conftest import auth
from app.ingestion.pipeline import process_document, register_source
from app.rag.answer import NOT_FOUND, SYSTEM_PROMPT, ask, extract_citations, source_tag
from app.agent.graph import AgentDeps
from app.rag.retrieval import Retriever


class FakeLLM:
    """Returns a canned reply and remembers what it was sent."""
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


@pytest.fixture
def loaded(tmp_path, registry, store, embedder):
    p = tmp_path / "ml.md"
    p.write_text("# Overfitting\nOverfitting means memorizing noise in training data.\n"
                 "# Cooking\nBoil pasta in salted water for ten minutes.\n")
    doc_id = register_source(registry, user_id="alice", workspace="w1", source=str(p))
    process_document(doc_id, user_id="alice", workspace="w1", registry=registry,
                     store=store, embedder=embedder)


def test_source_tag_prefers_page_then_section():
    assert source_tag({"file_name": "a.pdf", "page": 2, "section": None}) == "a.pdf, page 2"
    assert source_tag({"file_name": "a.md", "page": None, "section": "Intro"}) == "a.md, Intro"
    assert source_tag({"file_name": "a.md", "page": None, "section": None}) == "a.md"


def test_answer_with_valid_citation(loaded, store, embedder):
    llm = FakeLLM("Overfitting is memorizing noise [ml.md, Overfitting].")
    res = ask("what is overfitting", user_id="alice", workspace="w1",
              store=store, embedder=embedder, llm=llm)
    assert res.found and [c.tag for c in res.citations] == ["ml.md, Overfitting"]
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT and "memorizing noise" in user and "what is overfitting" in user


def test_invented_citation_is_dropped():
    hits = [{"file_name": "a.md", "page": None, "section": "S", "text": "t", "score": 0.9}]
    assert extract_citations("x [a.md, S] y [fake.pdf, page 9]", hits)[0].tag == "a.md, S"
    assert len(extract_citations("x [a.md, S] y [fake.pdf, page 9]", hits)) == 1


def test_multi_source_bracket_is_split():
    hits = [{"file_name": "a.md", "page": None, "section": "S", "text": "t", "score": 0.9},
            {"file_name": "b.pdf", "page": 3, "section": None, "text": "u", "score": 0.8}]
    assert len(extract_citations("claim [a.md, S; b.pdf, page 3]", hits)) == 2


def test_model_says_not_found(loaded, store, embedder):
    res = ask("capital of France?", user_id="alice", workspace="w1", store=store,
              embedder=embedder, llm=FakeLLM("I couldn't find this in your documents. (extra)"))
    assert not res.found and res.answer == NOT_FOUND and res.citations == []


def test_empty_workspace_skips_llm(store, embedder):
    llm = FakeLLM("should not be used")
    res = ask("anything", user_id="alice", workspace="empty", store=store, embedder=embedder, llm=llm)
    assert not res.found and llm.calls == []


def test_other_users_documents_never_reach_the_prompt(loaded, store, embedder):
    llm = FakeLLM("whatever")
    res = ask("what is overfitting", user_id="bob", workspace="w1", store=store,
              embedder=embedder, llm=llm)
    assert not res.found and llm.calls == []


def test_ask_endpoint(loaded, store, embedder, monkeypatch):
    llm = FakeLLM("Noise [ml.md, Overfitting].")
    monkeypatch.setattr(api, "get_agent_deps", lambda: AgentDeps(
        Retriever(store, embedder, "dense"), {"small": llm, "large": llm}))
    c = TestClient(api.app)
    r = c.post("/ask", headers=auth("alice"),
               json={"question": "what is overfitting", "workspace": "w1"})
    body = r.json()
    assert r.status_code == 200 and body["found"] and body["citations"][0]["file_name"] == "ml.md"
    assert c.post("/ask", headers=auth("alice"), json={"question": "  "}).status_code == 400
    bad = c.post("/ask", headers=auth("alice"), json={"question": "hi", "strategy": "nope"})
    assert bad.status_code == 400 and "Unknown strategy" in bad.json()["detail"]
    r2 = c.post("/ask", headers=auth("alice"),
                json={"question": "what is overfitting", "workspace": "w1", "strategy": "basic"})
    assert r2.json()["source"] == "documents" and r2.json()["trace"]


def test_fullwidth_brackets_are_normalised(loaded, store, embedder):
    llm = FakeLLM("Noise【ml.md, Overfitting】.")
    res = ask("what is overfitting", user_id="alice", workspace="w1",
              store=store, embedder=embedder, llm=llm)
    assert res.answer == "Noise [ml.md, Overfitting]." and len(res.citations) == 1
