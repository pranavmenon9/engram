"""Streamlit page for reviewing generated questions by hand.

    streamlit run eval/review.py

Every candidate in eval/candidates.jsonl is shown with the passage(s) it was written from.
You can edit the question and reference answer, then Approve or Reject. Decisions are saved
to eval/golden_set.json immediately (status: pending / approved / rejected); only approved
questions are used by eval/run_eval.py. For unanswerable questions, use "Search the corpus"
to check the documents really cannot answer it - if they can, reject it.
"""
import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
CANDIDATES, GOLDEN = ROOT / "candidates.jsonl", ROOT / "golden_set.json"

st.set_page_config(page_title="Review questions", page_icon="✅", layout="wide")


def load_candidates() -> list[dict]:
    rows = [json.loads(l) for l in CANDIDATES.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if not r.get("skipped")]


def load_golden() -> dict[str, dict]:
    if GOLDEN.exists():
        return {r["key"]: r for r in json.loads(GOLDEN.read_text(encoding="utf-8"))}
    return {}


def save_golden(golden: dict[str, dict], order: list[str]) -> None:
    rows = [golden[k] for k in order if k in golden]
    tmp = GOLDEN.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(GOLDEN)


if not CANDIDATES.exists():
    st.error("eval/candidates.jsonl not found. Run eval/generate_questions.py first.")
    st.stop()

cands = load_candidates()
golden = load_golden()
order = [c["key"] for c in cands]
status_of = lambda k: golden.get(k, {}).get("status", "pending")  # noqa: E731

st.title("Review evaluation questions")
counts = {s: sum(1 for k in order if status_of(k) == s) for s in ("pending", "approved", "rejected")}
by_type = {t: sum(1 for k in order if status_of(k) == "approved" and
                  next(c for c in cands if c["key"] == k)["question_type"] == t)
           for t in ("single_doc", "multi_doc", "unanswerable")}
st.progress(1 - counts["pending"] / max(len(order), 1),
            text=f"{counts['approved']} approved · {counts['rejected']} rejected · "
                 f"{counts['pending']} pending of {len(order)}")
st.caption(f"Approved so far by type: {by_type}")

with st.sidebar:
    kind = st.selectbox("Question type", ["all", "single_doc", "multi_doc", "unanswerable"])
    which = st.selectbox("Show", ["pending", "approved", "rejected", "all"])

visible = [c for c in cands if (kind == "all" or c["question_type"] == kind)
           and (which == "all" or status_of(c["key"]) == which)]
if not visible:
    st.success("Nothing to show with these filters.")
    st.stop()

pos = st.session_state.get("pos", 0) % len(visible)
c = visible[pos]
cur = golden.get(c["key"], c)
st.subheader(f"{pos + 1} / {len(visible)}  ·  {c['question_type']}  ·  status: {status_of(c['key'])}")

question = st.text_area("Question (edit if needed)", cur["question"], height=90, key=f"q{c['key']}")
answer = st.text_area("Reference answer (edit if needed)", cur["reference_answer"], height=110,
                      key=f"a{c['key']}")

for i, ctx in enumerate(c["reference_contexts"], 1):
    where = f"page {ctx['page']}" if ctx.get("page") else (ctx.get("section") or "")
    with st.expander(f"Source {i}: {ctx['file_name']} {where}", expanded=True):
        st.write(ctx["text"])

if c["question_type"] == "unanswerable":
    if st.button("Search the corpus (is it really unanswerable?)"):
        import sys
        sys.path.insert(0, str(ROOT))
        import common
        from app.ingestion.embedder import get_embedder
        from app.ingestion.store import get_store
        hits = get_store().search(user_id=common.EVAL_USER, workspace=common.EVAL_WORKSPACE,
                                  query_vector=get_embedder().embed_query(question), top_k=3)
        for h in hits:
            st.caption(f"{h['file_name']} (similarity {h['score']:.2f})")
            st.write(h["text"][:500])


def decide(status: str) -> None:
    rec = {**c, "question": question.strip(), "reference_answer": answer.strip(), "status": status}
    golden[c["key"]] = rec
    save_golden(golden, order)
    # In the "pending" view the decided item drops out of the list, so the same position
    # now shows the next question; in other views, step forward manually.
    st.session_state["pos"] = pos if which == "pending" else pos + 1


b1, b2, b3, b4 = st.columns(4)
if b1.button("✅ Approve", type="primary", use_container_width=True):
    decide("approved")
    st.rerun()
if b2.button("❌ Reject", use_container_width=True):
    decide("rejected")
    st.rerun()
if b3.button("⬅ Previous", use_container_width=True):
    st.session_state["pos"] = pos - 1
    st.rerun()
if b4.button("Skip ➡", use_container_width=True):
    st.session_state["pos"] = pos + 1
    st.rerun()
