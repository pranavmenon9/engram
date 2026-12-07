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


def overlaps(hit_text: str, gold_text: str, min_chars: int = 150) -> bool:
    """True if the two passages share a long run of identical text.

    Used when the corpus was chunked differently from the golden set (chunk-size experiments):
    chunk ids no longer match, but a retrieved chunk that contains (or lies inside) the gold
    passage still found the right evidence. The run must cover at least half of the shorter
    passage (capped at min_chars), so sharing one sentence of boilerplate does not count.
    """
    from difflib import SequenceMatcher

    need = min(min_chars, len(hit_text) // 2, len(gold_text) // 2)
    m = SequenceMatcher(None, hit_text, gold_text, autojunk=False).find_longest_match(
        0, len(hit_text), 0, len(gold_text))
    return m.size >= max(need, 1)


def canonical_ids(hits: list[dict], gold_contexts: list[dict], match: str = "chunk") -> list[str]:
    """Rewrite each retrieved hit's id to the gold chunk id it matches (if any), so the
    ordinary id-based metrics above work for both matching styles."""
    ids = []
    for h in hits:
        cid = h["chunk_id"]
        if match == "overlap":
            for g in gold_contexts:
                if g["file_name"] == h["file_name"] and overlaps(h["text"], g["text"]):
                    cid = g["chunk_id"]
                    break
        ids.append(cid)
    return ids
