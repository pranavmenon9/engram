"""Pilot: RAGAS test-set generator on our chunks (kept so the pilot numbers can be re-run).

Result recorded in PROGRESS.md: 9 questions took 11 min and 109K tokens on the Groq free tier,
and many were not self-contained or mixed unrelated papers, so Phase 2 uses
eval/generate_questions.py instead.

    python eval/ragas_pilot.py --chunks 40 --size 8 --out eval/pilot.json

Why chunks from our own store: RAGAS then writes each question from chunks that exist in
Qdrant, so "did retrieval find the right chunk?" can be checked exactly later. We sample a
spread of chunks (round-robin over files) and skip reference lists / garbled text.
Groq's free tier allows only 8,000 tokens per minute, so we run with low concurrency and
long retries, and print the token usage so the cost of a run is a measured number.
"""
import argparse
import json
import random
import re
import time
from collections import defaultdict

import common  # noqa: F401  (must come first)

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion.store import get_store  # noqa: E402


class TokenCounter(BaseCallbackHandler):
    """Adds up token usage reported by the LLM so we can state real costs."""
    def __init__(self):
        self.calls, self.prompt, self.completion = 0, 0, 0

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        for gens in response.generations:
            for g in gens:
                usage = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                self.prompt += usage.get("input_tokens", 0)
                self.completion += usage.get("output_tokens", 0)


def good_chunk(text: str) -> bool:
    letters = sum(c.isalpha() for c in text)
    return (len(text) >= 500 and letters / len(text) >= 0.65
            and text.lower().count("et al") < 6 and len(re.findall(r"arxiv|doi:|http", text.lower())) < 3)


def load_chunks(n: int, seed: int) -> list[Document]:
    """Round-robin over files so every document contributes, not just the longest ones."""
    store = get_store()
    by_file: dict[str, list] = defaultdict(list)
    offset = None
    while True:
        points, offset = store.client.scroll(store.collection, limit=500, offset=offset,
                                             with_payload=True)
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
    return [Document(page_content=p.payload["text"],
                     metadata={"chunk_id": str(p.id), "file_name": p.payload["file_name"],
                               "page": p.payload["page"], "section": p.payload["section"]})
            for p in picked]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=150, help="chunks to feed RAGAS")
    ap.add_argument("--size", type=int, default=170, help="questions to generate")
    ap.add_argument("--model", default=get_settings().groq_model_large)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(common.ROOT / "eval" / "candidates.json"))
    a = ap.parse_args()

    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator

    counter = TokenCounter()
    llm = LangchainLLMWrapper(ChatGroq(model=a.model, temperature=0, max_retries=8,
                                       reasoning_effort="low", callbacks=[counter],
                                       api_key=get_settings().groq_api_key))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(
        model_name=get_settings().embedding_model, model_kwargs={"device": "cpu"}))
    docs = load_chunks(a.chunks, a.seed)
    print(f"Using {len(docs)} chunks from {len({d.metadata['file_name'] for d in docs})} files")

    t0 = time.time()
    gen = TestsetGenerator(llm=llm, embedding_model=emb)
    testset = gen.generate_with_chunks(
        docs, testset_size=a.size, raise_exceptions=False,
        run_config=RunConfig(max_workers=2, timeout=240, max_retries=10, max_wait=90))
    df = testset.to_pandas()

    by_text = {d.page_content: d.metadata for d in docs}
    rows = []
    for r in df.to_dict("records"):
        ctxs = r.get("reference_contexts") or []
        rows.append({
            "question": r["user_input"], "reference_answer": r["reference"],
            "question_type": r.get("synthesizer_name"),
            "reference_contexts": [{"text": c, **{k: by_text.get(c, {}).get(k) for k in
                                    ("chunk_id", "file_name", "page", "section")}} for c in ctxs],
            "answerable": True, "reviewed": False,
        })
    json.dump(rows, open(a.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    mins = (time.time() - t0) / 60
    print(f"Wrote {len(rows)} questions to {a.out} in {mins:.1f} min")
    print(f"LLM calls: {counter.calls}, tokens: {counter.prompt} in + {counter.completion} out "
          f"= {counter.prompt + counter.completion}")


if __name__ == "__main__":
    main()
