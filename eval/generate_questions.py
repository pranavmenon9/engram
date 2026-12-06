"""Generate candidate evaluation questions from the evaluation corpus (own generator).

    python eval/generate_questions.py --single 8 --multi 4 --unanswerable 4 --out eval/pilot.jsonl
    python eval/generate_questions.py            # full run (defaults: 110 / 40 / 25)

Three kinds of question, because each tests something different:
- single_doc: written from ONE chunk; tests plain retrieval + answering.
- multi_doc: written from two chunks of DIFFERENT documents about a related concept
  (found by embedding similarity); tests whether retrieval brings both.
- unanswerable: off-topic or too-specific questions the corpus can't answer; tests that the
  assistant says "I couldn't find this" instead of making something up.

Why not RAGAS's generator: see PROGRESS.md (too many tokens for Groq's free tier, and many
questions were not self-contained). Output is a CANDIDATE list: a human reviews every
question (eval/review.py) before it becomes eval/golden_set.json.
The script saves after every question and skips finished work, so it can be re-run after a
Groq daily-limit pause.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict

import common  # noqa: F401  (must come first)

from qdrant_client import models  # noqa: E402

from app.ingestion.store import get_store  # noqa: E402
from llm_util import DailyLimitReached, RateLimitedLLM  # noqa: E402

SYSTEM = "You write evaluation questions for a document-search system. Reply with JSON only."

RULES = """Rules for the question:
- It must make sense to someone who has NOT seen the passage(s): name the specific method, concept or system (say "In the Adam optimizer...", never "in the described method").
- Do NOT use the words: passage, text, document, paper, article, above, described, following, "this work". Do not mention figure or table numbers.
- Ask about a concept, mechanism, definition, result or reason. Not about authors, citations, acknowledgements or page layout.
- If the material does not make clear WHICH model, method or topic it is about, do not guess: reply {{"skip": true}}.
- The reference answer is 1-3 sentences and uses only the given material."""

SINGLE = """Passage:
{text}

Write ONE question that can be answered using ONLY this passage.
{rules}
If the passage is mostly a bibliography or list of references, a table of numbers, or boilerplate, reply {{"skip": true}}.
JSON: {{"question": "...", "answer": "..."}}"""

MULTI = """Passage A:
{a}

Passage B:
{b}

Write ONE question that needs information from BOTH passages, the kind a student would naturally ask when comparing two methods or concepts. Do not force a link.
{rules}
If the passages are not about related concepts, so no natural question links them, reply {{"skip": true}}.
JSON: {{"question": "...", "answer": "..."}}"""

NEAR_MISS = """Write {n} questions about machine learning and NLP that sound like a collection of well-known ML papers
and Wikipedia/scikit-learn articles could answer them, but that ask for very specific facts such a collection
almost certainly does NOT contain (keep each question under 25 words, and never mention papers, Wikipedia or any source): exact hardware bills or training time of a specific run, results of models
released after 2024, internal company decisions, private details about authors, exact dataset sizes
of unnamed proprietary data, code-level details. Make each question self-contained.
JSON: {{"questions": ["...", "..."]}}"""

OFF_TOPIC = [
    "What is a good recipe for vegetable biryani?", "Who won the 2018 FIFA World Cup?",
    "What is the capital city of Australia?", "How many calories are in a banana?",
    "What are the symptoms of seasonal flu?", "How do I change a flat bicycle tyre?",
    "What is the tallest mountain in Africa?", "When did the Roman Empire fall?",
    "What is the best way to learn to play the guitar?", "How does compound interest work for a savings account?",
    "What causes the northern lights?", "Which planets in the solar system have rings?",
]

BAD_WORDS = re.compile(r"\b(passage|passages|text|document|paper|article|above|described|following|figure|fig\.|table)\b|this work",
                       re.I)


def good_chunk(text: str) -> bool:
    letters = sum(c.isalpha() for c in text)
    return (len(text) >= 500 and letters / len(text) >= 0.65
            and text.lower().count("et al") < 6 and len(re.findall(r"arxiv|doi:|http", text.lower())) < 3)


def sample_chunks(store, n: int, seed: int) -> list:
    """Round-robin over files so every document contributes, not just the longest ones."""
    by_file, offset = defaultdict(list), None
    while True:
        points, offset = store.client.scroll(store.collection, limit=500, offset=offset,
                                             with_payload=True, with_vectors=True)
        for p in points:
            if good_chunk(p.payload["text"]):
                by_file[p.payload["file_name"]].append(p)
        if offset is None:
            break
    rng = random.Random(seed)
    for pts in by_file.values():
        rng.shuffle(pts)
    picked, files = [], sorted(by_file)
    while len(picked) < n and any(by_file.values()):
        for f in files:
            if by_file[f] and len(picked) < n:
                picked.append(by_file[f].pop())
    return picked


def ref(p) -> dict:
    pl = p.payload
    return {"chunk_id": str(p.id), "file_name": pl["file_name"], "page": pl["page"],
            "section": pl["section"], "text": pl["text"]}


def clean(q: dict | None) -> dict | None:
    if not q or q.get("skip") or not q.get("question") or not q.get("answer"):
        return None
    question = q["question"].strip()
    if BAD_WORDS.search(question) or len(question) < 25 or not question.endswith("?"):
        return None
    return {"question": question, "reference_answer": q["answer"].strip()}


def partner(store, p, rng):
    """Nearest chunk from a DIFFERENT document, if similar enough to be 'about the same thing'."""
    flt = models.Filter(
        must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=common.EVAL_USER)),
              models.FieldCondition(key="workspace", match=models.MatchValue(value=common.EVAL_WORKSPACE))],
        must_not=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=p.payload["doc_id"]))])
    res = store.client.query_points(store.collection, query=p.vector, query_filter=flt, limit=8,
                                    with_payload=True).points
    res = [r for r in res if r.score >= 0.72 and good_chunk(r.payload["text"])]
    return rng.choice(res[:3]) if res else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", type=int, default=110)
    ap.add_argument("--multi", type=int, default=40)
    ap.add_argument("--unanswerable", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None, help="Groq model (default: GROQ_MODEL_LARGE)")
    ap.add_argument("--out", default=str(common.ROOT / "eval" / "candidates.jsonl"))
    a = ap.parse_args()

    store, llm, rng = get_store(), RateLimitedLLM(a.model), random.Random(a.seed)
    done = {}
    try:
        for line in open(a.out, encoding="utf-8"):
            r = json.loads(line)
            done[r["key"]] = r
    except FileNotFoundError:
        pass
    out = open(a.out, "a", encoding="utf-8")
    t0, kept = time.time(), defaultdict(int)

    def save(rec):
        rec["generator_model"] = llm.model  # a run can be resumed with another model after a daily limit
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        done[rec["key"]] = rec
        if not rec.get("skipped"):
            kept[rec["question_type"]] += 1

    def have(kind):  # questions of this kind already kept in earlier runs
        return sum(1 for r in done.values() if r["question_type"] == kind and not r.get("skipped"))

    try:
        # 1) single-document: oversample chunks because some get skipped or filtered
        want = a.single - have("single_doc")
        for p in sample_chunks(store, int((a.single + 20) * 1.3), a.seed) if want > 0 else []:
            if sum(kept.values()) >= 10**9 or have("single_doc") >= a.single:
                break
            key = f"single:{p.id}"
            if key in done:
                continue
            q = clean(llm.complete_json(SYSTEM, SINGLE.format(text=p.payload["text"], rules=RULES)))
            save({"key": key, "question_type": "single_doc", "answerable": True,
                  "skipped": q is None, **(q or {}), "reference_contexts": [ref(p)]})
            print(f"  single {have('single_doc')}/{a.single}  {'skip' if q is None else q['question'][:90]}", flush=True)

        # 2) multi-document
        for p in sample_chunks(store, int(a.multi * 3), a.seed + 1) if have("multi_doc") < a.multi else []:
            if have("multi_doc") >= a.multi:
                break
            b = partner(store, p, rng)
            key = f"multi:{p.id}"
            if key in done:
                continue
            if b is None:
                save({"key": key, "question_type": "multi_doc", "skipped": True})
                continue
            q = clean(llm.complete_json(SYSTEM, MULTI.format(a=p.payload["text"], b=b.payload["text"], rules=RULES)))
            save({"key": key, "question_type": "multi_doc", "answerable": True, "skipped": q is None,
                  **(q or {}), "reference_contexts": [ref(p), ref(b)]})
            print(f"  multi {have('multi_doc')}/{a.multi}  {'skip' if q is None else q['question'][:90]}", flush=True)

        # 3) unanswerable: fixed off-topic list + LLM-written near-misses
        n_off = min(len(OFF_TOPIC), a.unanswerable // 2)
        for i, qtext in enumerate(OFF_TOPIC[:n_off]):
            key = f"unans-off:{i}"
            if key not in done:
                save({"key": key, "question_type": "unanswerable", "answerable": False, "question": qtext,
                      "reference_answer": "Not answerable from the documents.", "reference_contexts": []})
        if "unans-near:0" not in done and a.unanswerable - n_off > 0:
            res = llm.complete_json(SYSTEM, NEAR_MISS.format(n=a.unanswerable - n_off), max_tokens=1500)
            for i, qtext in enumerate((res or {}).get("questions", [])[: a.unanswerable - n_off]):
                save({"key": f"unans-near:{i}", "question_type": "unanswerable", "answerable": False,
                      "question": qtext, "reference_answer": "Not answerable from the documents.",
                      "reference_contexts": []})
    except DailyLimitReached as e:
        print("\nGroq daily limit reached; progress is saved. Re-run the same command later.\n", str(e)[:200])
        sys.exit(2)
    finally:
        out.close()

    n = {k: sum(1 for r in done.values() if r["question_type"] == k and not r.get("skipped"))
         for k in ("single_doc", "multi_doc", "unanswerable")}
    print(f"\nKept so far: {n}  |  this run: {(time.time() - t0) / 60:.1f} min, {llm.calls} LLM calls, "
          f"{llm.prompt_tokens} in + {llm.completion_tokens} out tokens")


if __name__ == "__main__":
    main()
