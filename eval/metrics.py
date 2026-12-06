"""Retrieval metrics. Pure functions, no model calls, so they are cheap and testable.

A question has one or more *gold chunks* (the chunks it was written from). For each
question we look at the ranked list of retrieved chunks:
- hit@k: 1 if ANY gold chunk is in the top k, else 0. Averaged over questions = hit rate.
- MRR: 1/rank of the first gold chunk (0 if none retrieved). It rewards ranking it high.
We report them at chunk level (exact chunk) and document level (right file, any chunk),
because a "near miss" in the right paper is much less bad than the wrong paper entirely.
"""


def first_rank(retrieved_ids: list[str], gold_ids: set[str]) -> int | None:
    """1-based rank of the first retrieved id that is gold, or None."""
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in gold_ids:
            return i
    return None


def hit_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    r = first_rank(retrieved_ids[:k], gold_ids)
    return 1.0 if r else 0.0


def reciprocal_rank(retrieved_ids: list[str], gold_ids: set[str]) -> float:
    r = first_rank(retrieved_ids, gold_ids)
    return 1.0 / r if r else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def all_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    """1 if EVERY gold chunk is in the top k. For multi-document questions this asks
    whether retrieval brought back all the pieces needed, not just one of them."""
    return 1.0 if gold_ids and gold_ids <= set(retrieved_ids[:k]) else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]
