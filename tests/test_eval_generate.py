import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from generate_questions import clean, good_chunk  # noqa: E402
from llm_util import RateLimitedLLM  # noqa: E402


def test_clean_accepts_self_contained_question():
    q = clean({"question": "Why does Adam use bias correction for its moment estimates?", "answer": "x"})
    assert q and q["reference_answer"] == "x"


def test_clean_rejects_context_dependent_questions():
    for bad in ["What does the passage say about dropout in this paper?",
                "What is shown in Figure 3 about scaling laws for models?",
                "How is it described in the following section about training?",
                "Short?", "Not a question about anything at all."]:
        assert clean({"question": bad, "answer": "x"}) is None, bad


def test_clean_rejects_skip_and_missing_fields():
    assert clean({"skip": True}) is None and clean(None) is None
    assert clean({"question": "Why does Adam use bias correction here?"}) is None


def test_good_chunk_filters_references_and_numbers():
    prose = "Gradient descent updates parameters in the direction of the negative gradient. " * 8
    refs = "Smith et al. (2019). Title. arXiv:1901.0001 http://x.org " * 12
    assert good_chunk(prose) and not good_chunk(refs) and not good_chunk("1 2 3 4 5 " * 100)


def test_rate_limiter_counts_only_last_minute(monkeypatch):
    llm = RateLimitedLLM.__new__(RateLimitedLLM)
    llm.window = __import__("collections").deque([[0.0, 5000], [100.0, 700]])
    monkeypatch.setattr("llm_util.time.time", lambda: 110.0)
    assert llm._used() == 700  # the 5000-token call is more than 60 s old
