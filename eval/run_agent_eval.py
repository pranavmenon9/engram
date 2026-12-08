"""Compare agent strategies (and the model router) on a fixed sample of the golden set.

    python eval/run_agent_eval.py --specs basic,corrective,self_rag,adaptive,full --answerable 15 --unanswerable 15
    python eval/run_agent_eval.py --specs basic:small,basic:large,adaptive   # router vs one model

A spec is `strategy` or `strategy:size`, where size (small | large) is the model that writes the
answer when the strategy does not route (default small = gpt-oss-20b). Every spec sees exactly the
same questions, so the table is a fair comparison.

How it stays affordable on Groq's free tier:
- Retrieval (slow with the reranker) and web results are cached on disk, so each distinct query is
  searched once; the saved time is added back to the latency so the numbers stay honest.
- Results are appended to eval/results/<name>.jsonl after every question. If a daily token limit
  stops the run, running the same command again resumes where it left off.
- Correctness is judged by an LLM against the golden reference answer (one short call per answer).
"""
import argparse
import hashlib
import json
import random
import time
from collections import defaultdict

import common  # noqa: F401  (must come first: points at the evaluation store)

from metrics import mean, percentile  # noqa: E402

from app.agent.graph import STRATEGIES, AgentDeps, run_agent  # noqa: E402
from app.agent.websearch import WebSearchError, get_web_search  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.ingestion.embedder import get_embedder  # noqa: E402
from app.ingestion.store import get_store  # noqa: E402
from app.rag.retrieval import build_retriever  # noqa: E402
from llm_util import DailyLimitReached, RateLimitedLLM  # noqa: E402

CACHE_PATH = common.ROOT / "data" / "agent_eval_cache.json"

JUDGE = """You grade a candidate answer against a reference answer for the same question.
Reply with JSON only: {"verdict": "correct" | "partial" | "incorrect"}
correct = states the same key facts as the reference. partial = some of them, with parts missing or wrong.
incorrect = different, contradicts the reference, or says the information was not found."""


class DiskCache:
    def __init__(self, path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        # Re-read first so two runs sharing the file add to it instead of overwriting each other.
        if self.path.exists():
            try:
                self.data = {**json.loads(self.path.read_text(encoding="utf-8")), **self.data}
            except json.JSONDecodeError:
                pass
        self.data[key] = value
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        tmp.replace(self.path)


class CachedRetriever:
    def __init__(self, inner, cache: DiskCache):
        self.inner, self.cache, self.saved = inner, cache, 0.0

    def search(self, *, user_id, workspace, query, top_k=5):
        key = "r|" + hashlib.md5(f"{user_id}|{workspace}|{top_k}|{query}".encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            self.saved += hit["seconds"]
            return hit["hits"]
        t0 = time.time()
        hits = self.inner.search(user_id=user_id, workspace=workspace, query=query, top_k=top_k)
        self.cache.put(key, {"hits": hits, "seconds": time.time() - t0})
        return hits


class CachedWeb:
    def __init__(self, inner, cache: DiskCache):
        self.inner, self.cache, self.saved = inner, cache, 0.0

    def search(self, query):
        key = "w|" + hashlib.md5(query.encode()).hexdigest()
        hit = self.cache.get(key)
        if hit:
            self.saved += hit["seconds"]
            return hit["hits"]
        t0 = time.time()
        hits = self.inner.search(query)  # may raise WebSearchError: not cached, tried again next time
        self.cache.put(key, {"hits": hits, "seconds": time.time() - t0})
        return hits


def outcome(res, answerable: bool) -> str:
    if res.source == "web":
        return "web"
    if not res.found:
        return "refused"
    return "docs_answer" if res.source == "documents" else "chitchat"


def summarise(records: list[dict]) -> dict:
    by_spec = defaultdict(list)
    for r in records:
        by_spec[r["spec"]].append(r)
    out = {}
    for spec, rows in by_spec.items():
        ans = [r for r in rows if r["answerable"]]
        un = [r for r in rows if not r["answerable"]]
        cited = [r for r in ans if r["found"]]
        out[spec] = {
            "n_answerable": len(ans), "n_unanswerable": len(un),
            "answerable": {
                "correct": mean([r.get("verdict") == "correct" for r in ans]),
                "correct_or_partial": mean([r.get("verdict") in ("correct", "partial") for r in ans]),
                "false_refusal": mean([not r["found"] for r in ans]),
                "answered_from_web": mean([r["source"] == "web" for r in ans]),
                "citation_rate": mean([r["n_citations"] > 0 for r in cited]) if cited else 0.0,
            },
            "unanswerable": {
                "refused": mean([r["outcome"] == "refused" for r in un]),
                "web_labelled": mean([r["outcome"] == "web" for r in un]),
                "answered_from_docs": mean([r["outcome"] == "docs_answer" for r in un]),
                "chitchat": mean([r["outcome"] == "chitchat" for r in un]),
            },
            "latency_s_mean": mean([r["latency"] for r in rows]),
            "latency_s_p95": percentile([r["latency"] for r in rows], 95),
            "tokens_per_question": mean([r["tokens"] for r in rows]),
            "llm_calls_per_question": mean([r["llm_calls"] for r in rows]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", default="basic,corrective,self_rag,adaptive,full")
    ap.add_argument("--answerable", type=int, default=15)
    ap.add_argument("--unanswerable", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="agent_compare")
    ap.add_argument("--mode", default=None, choices=["dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--small-model", default=None, help="model for the 'small' role (helper steps + small answers)")
    ap.add_argument("--max-questions", type=int, default=0, help="only use the first N questions of the sample")
    ap.add_argument("--no-web", action="store_true", help="disable web search even if a key is set")
    ap.add_argument("--summarize-only", action="store_true")
    a = ap.parse_args()

    res_dir = common.ROOT / "eval" / "results"
    res_dir.mkdir(exist_ok=True)
    jsonl = res_dir / f"{a.name}.jsonl"
    records = [json.loads(l) for l in jsonl.read_text(encoding="utf-8").splitlines() if l.strip()] \
        if jsonl.exists() else []
    done = {(r["spec"], r["key"]) for r in records}

    specs = []
    for s in a.specs.split(","):
        name, _, size = s.strip().partition(":")
        if name not in STRATEGIES:
            raise SystemExit(f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)}")
        specs.append((s.strip(), name, size or "small"))

    golden = [q for q in json.loads(common.GOLDEN_SET.read_text(encoding="utf-8")) if q.get("status") == "approved"]
    rng = random.Random(a.seed)
    answerable = rng.sample([q for q in golden if q["answerable"]], a.answerable)
    unanswerable = rng.sample([q for q in golden if not q["answerable"]], a.unanswerable)
    questions = [q for pair in zip(answerable, unanswerable) for q in pair] \
        + answerable[len(unanswerable):] + unanswerable[len(answerable):]  # interleave so a partial run is balanced

    if a.max_questions:
        questions = questions[:a.max_questions]

    if not a.summarize_only:
        s = get_settings()
        cache = DiskCache(CACHE_PATH)
        retriever = CachedRetriever(build_retriever(get_store(), get_embedder(), s, a.mode), cache)
        real_web = None if a.no_web else get_web_search()
        web = CachedWeb(real_web, cache) if real_web else None
        small, large = RateLimitedLLM(a.small_model or s.groq_model_small), RateLimitedLLM(s.groq_model_large)
        deps = AgentDeps(retriever=retriever, llms={"small": small, "large": large}, web=web)
        print(f"web search: {'on' if web else 'OFF (no TAVILY_API_KEY)'}; retrieval: {a.mode or s.retrieval_mode}")
        judge_llm = small

        def tokens():
            return sum(l.prompt_tokens + l.completion_tokens for l in (small, large))

        try:
            for n, q in enumerate(questions, 1):
                for label, name, size in specs:
                    if (label, q["key"]) in done:
                        continue
                    t0, saved0 = time.time(), retriever.saved + (web.saved if web else 0.0)
                    tok0, calls0 = tokens(), small.calls + large.calls
                    res = run_agent(q["question"], user_id=common.EVAL_USER, workspace=common.EVAL_WORKSPACE,
                                    cfg=STRATEGIES[name], deps=deps, answer_size=size, top_k=5)
                    rec = {"spec": label, "key": q["key"], "question_type": q["question_type"],
                           "answerable": q["answerable"], "question": q["question"], "answer": res.answer,
                           "found": res.found, "source": res.source, "n_citations": len(res.citations),
                           "trace": res.trace, "outcome": outcome(res, q["answerable"]),
                           "latency": time.time() - t0 + (retriever.saved + (web.saved if web else 0.0) - saved0),
                           "tokens": tokens() - tok0, "llm_calls": small.calls + large.calls - calls0}
                    if q["answerable"] and res.found:
                        j = judge_llm.complete_json(JUDGE, f"Question: {q['question']}\n\nReference answer: "
                                                    f"{q['reference_answer']}\n\nCandidate answer: {res.answer[:1500]}")
                        rec["verdict"] = (j or {}).get("verdict", "incorrect")
                    elif q["answerable"]:
                        rec["verdict"] = "incorrect"  # refused an answerable question
                    records.append(rec)
                    with jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"  q{n}/{len(questions)} {label:<12} {rec['outcome']:<11} {rec['latency']:.0f}s "
                          f"{rec['tokens']} tok", flush=True)
        except DailyLimitReached as e:
            print(f"\nStopped: Groq daily limit reached ({str(e)[:120]}). Run the same command again later to resume.")
        except WebSearchError as e:
            print(f"\nStopped: {e}")

    wanted = {l for l, _, _ in specs}
    have = {(r["spec"], r["key"]) for r in records}
    keys = {q["key"] for q in questions if all((l, q["key"]) in have for l in wanted)}  # fully evaluated only
    final = summarise([r for r in records if r["spec"] in wanted and r["key"] in keys])
    print(f"summary covers {len(keys)} questions that every spec completed")
    (res_dir / f"{a.name}.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
