"""Evaluate the RAG pipeline on the reviewed golden set.

    python eval/run_eval.py --retrieval-only                 # fast, no LLM: retrieval metrics only
    python eval/run_eval.py --answer-sample 60 --judge 30    # full baseline (uses Groq)
    python eval/run_eval.py --include-pending --retrieval-only   # try it on unreviewed candidates

What is measured (all numbers come from this script, nothing is typed in by hand):
- Retrieval, on ALL approved answerable questions (cheap: only the local embedding model):
  hit@k and MRR at chunk level, hit@k at document level, all-gold@k for multi-document questions.
- Generation, on a random sample of answerable questions plus ALL unanswerable ones:
  latency, tokens, citation rate, refusal rate on unanswerable questions, false-refusal rate.
- Judged quality (optional, --judge N): RAGAS faithfulness and answer relevancy on N answered
  questions. LLM judging costs many tokens on Groq's free tier, so it runs on a sample.
Results are saved to eval/results/<name>.json so every later phase can be compared.
"""
import argparse
import json
import random
import time
from collections import defaultdict

import common  # noqa: F401  (must come first: points at the evaluation store)

from metrics import all_at_k, canonical_ids, hit_at_k, mean, percentile, reciprocal_rank  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion.embedder import get_embedder  # noqa: E402
from app.ingestion.store import get_store  # noqa: E402
from app.rag.retrieval import build_retriever  # noqa: E402

K = 5


def load_questions(include_pending: bool) -> list[dict]:
    if include_pending:
        rows = [json.loads(l) for l in (common.ROOT / "eval" / "candidates.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        return [r for r in rows if not r.get("skipped")]
    if not common.GOLDEN_SET.exists():
        raise SystemExit("eval/golden_set.json not found. Review questions first (streamlit run eval/review.py).")
    return [r for r in json.loads(common.GOLDEN_SET.read_text(encoding="utf-8"))
            if r.get("status") == "approved"]


def retrieval_metrics(questions: list[dict], retriever, match: str = "chunk") -> dict:
    per_type = defaultdict(lambda: defaultdict(list))
    todo = [q for q in questions if q["answerable"]]
    for n, q in enumerate(todo, 1):
        if n % 10 == 0:
            print(f"  retrieved {n}/{len(todo)}", flush=True)
        t0 = time.time()
        hits = retriever.search(user_id=common.EVAL_USER, workspace=common.EVAL_WORKSPACE,
                                query=q["question"], top_k=K)
        per_type["all"]["retrieval_s"].append(time.time() - t0)
        ids = canonical_ids(hits, q["reference_contexts"], match)
        gold = {c["chunk_id"] for c in q["reference_contexts"]}
        gold_files = {c["file_name"] for c in q["reference_contexts"]}
        files = [h["file_name"] for h in hits]
        for bucket in (q["question_type"], "all"):
            m = per_type[bucket]
            m["hit"].append(hit_at_k(ids, gold, K))
            m["mrr"].append(reciprocal_rank(ids, gold))
            m["doc_hit"].append(1.0 if gold_files & set(files) else 0.0)
            if len(gold) > 1:
                m["all_gold"].append(all_at_k(ids, gold, K))
    return {t: {"n": len(m["hit"]), f"hit@{K}": mean(m["hit"]), "MRR": mean(m["mrr"]),
                f"doc_hit@{K}": mean(m["doc_hit"]),
                **({f"all_gold@{K}": mean(m["all_gold"])} if m["all_gold"] else {}),
                **({"retrieval_s_mean": mean(m["retrieval_s"])} if m["retrieval_s"] else {})}
            for t, m in per_type.items()}


def generation_metrics(questions: list[dict], n_answerable: int, retriever, seed: int):
    from app.rag.answer import ask
    from app.rag.llm import get_llm

    llm = get_llm()
    rng = random.Random(seed)
    answerable = [q for q in questions if q["answerable"]]
    sample = rng.sample(answerable, min(n_answerable, len(answerable)))
    sample += [q for q in questions if not q["answerable"]]
    rows = []
    for i, q in enumerate(sample, 1):
        p0, c0, t0 = llm.prompt_tokens, llm.completion_tokens, time.time()
        res = ask(q["question"], user_id=common.EVAL_USER, workspace=common.EVAL_WORKSPACE,
                  retriever=retriever, llm=llm, top_k=K)
        rows.append({"q": q, "res": res, "latency": time.time() - t0,
                     "tokens": (llm.prompt_tokens - p0) + (llm.completion_tokens - c0)})
        print(f"  answered {i}/{len(sample)}  found={res.found}", flush=True)
    ans = [r for r in rows if r["q"]["answerable"]]
    unans = [r for r in rows if not r["q"]["answerable"]]
    lat = [r["latency"] for r in rows]
    summary = {
        "n_answerable": len(ans), "n_unanswerable": len(unans),
        "latency_s_mean": mean(lat), "latency_s_p50": percentile(lat, 50),
        "latency_s_p95": percentile(lat, 95),
        "tokens_per_question_mean": mean([r["tokens"] for r in rows]),
        "citation_rate": mean([1.0 if r["res"].found and r["res"].citations else 0.0 for r in ans]),
        "false_refusal_rate": mean([0.0 if r["res"].found else 1.0 for r in ans]),
        "refusal_rate_on_unanswerable": mean([0.0 if r["res"].found else 1.0 for r in unans]),
        "model": llm.model,
    }
    return summary, rows


def judge(rows: list[dict], n: int, seed: int, model: str) -> dict:
    """RAGAS faithfulness (is every claim supported by the retrieved chunks?) and answer
    relevancy (does the answer address the question?). Needs many LLM calls: keep n small."""
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    s = get_settings()
    answered = [r for r in rows if r["q"]["answerable"] and r["res"].found]
    random.Random(seed).shuffle(answered)
    answered = answered[:n]
    ds = EvaluationDataset.from_list([{
        "user_input": r["q"]["question"], "response": r["res"].answer,
        "retrieved_contexts": [h["text"] for h in r["res"].retrieved]} for r in answered])
    llm = LangchainLLMWrapper(ChatGroq(model=model, temperature=0, max_retries=10,
                                       reasoning_effort="low", api_key=s.groq_api_key))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name=s.embedding_model, model_kwargs={"device": "cpu"}))
    # Groq returns one completion per call, so answer relevancy uses strictness=1.
    result = evaluate(ds, metrics=[Faithfulness(), ResponseRelevancy(strictness=1)], llm=llm,
                      embeddings=emb, run_config=RunConfig(max_workers=1, timeout=300, max_retries=10,
                                                           max_wait=90), raise_exceptions=False)
    df = result.to_pandas()
    return {"n_judged": len(answered), "judge_model": model,
            "faithfulness": float(df["faithfulness"].mean(skipna=True)),
            "answer_relevancy": float(df["answer_relevancy"].mean(skipna=True)),
            "judge_failures": int(df[["faithfulness", "answer_relevancy"]].isna().any(axis=1).sum())}


def _save(out: dict, a):
    res_dir = common.ROOT / "eval" / "results"
    res_dir.mkdir(exist_ok=True)
    path = res_dir / f"{a.name}{'_DRYRUN' if a.include_pending else ''}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--answer-sample", type=int, default=60)
    ap.add_argument("--judge", type=int, default=0, help="questions to judge with RAGAS (0 = skip)")
    ap.add_argument("--judge-model", default=None, help="model for the judge (default: the large model)")
    ap.add_argument("--mode", default=None, choices=["dense", "hybrid", "hybrid_rerank"],
                    help="retrieval strategy (default: RETRIEVAL_MODE from settings)")
    ap.add_argument("--match", default="chunk", choices=["chunk", "overlap"],
                    help="'overlap' judges hits by shared text, for corpora chunked differently")
    ap.add_argument("--skip-retrieval", action="store_true",
                    help="skip the retrieval metrics (already measured; reranking makes them slow)")
    ap.add_argument("--include-pending", action="store_true", help="use unreviewed candidates (dry run only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    qs = load_questions(a.include_pending)
    store, embedder, s = get_store(), get_embedder(), get_settings()
    retriever = build_retriever(store, embedder, s, a.mode)
    out = {"name": a.name, "date": time.strftime("%Y-%m-%d"), "reviewed": not a.include_pending,
           "config": {"embedding_model": s.embedding_model, "chunk_size": s.chunk_size,
                      "chunk_overlap": s.chunk_overlap, "top_k": K, "search": retriever.mode, "match": a.match,
                      "reranker": s.reranker_model if retriever.mode == "hybrid_rerank" else None},
           "n_questions": {t: sum(1 for q in qs if q["question_type"] == t)
                           for t in ("single_doc", "multi_doc", "unanswerable")}}
    if not a.skip_retrieval:
        out["retrieval"] = retrieval_metrics(qs, retriever, a.match)
    if not a.retrieval_only:
        out["generation"], rows = generation_metrics(qs, a.answer_sample, retriever, a.seed)
        _save(out, a)  # keep the answers even if the judge later hits a rate limit
        if a.judge:
            out["judged"] = judge(rows, a.judge, a.seed, a.judge_model or s.groq_model_large)
    path = _save(out, a)
    print(json.dumps(out, indent=2))
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
