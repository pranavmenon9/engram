import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from metrics import first_rank, hit_at_k, mean, reciprocal_rank  # noqa: E402


def test_hit_at_k_respects_cutoff():
    assert hit_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert hit_at_k(["a", "b", "c"], {"c"}, 2) == 0.0


def test_hit_with_multiple_gold_chunks_uses_any():
    assert hit_at_k(["x", "b"], {"a", "b"}, 5) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == 1 / 3
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_first_rank_none_and_mean_empty():
    assert first_rank([], {"a"}) is None
    assert mean([]) == 0.0 and mean([1.0, 0.0]) == 0.5


def test_overlap_matches_a_chunk_inside_or_around_the_gold_passage():
    from metrics import canonical_ids, overlaps

    gold_text = "Dropout randomly zeroes activations during training. " * 6
    inside = gold_text[40:200]               # a smaller chunk cut from the gold passage
    around = "Intro sentence. " + gold_text + " Next section starts."   # a bigger chunk
    unrelated = "Completely different content about databases and indexes. " * 5
    assert overlaps(inside, gold_text) and overlaps(around, gold_text)
    assert not overlaps(unrelated, gold_text)

    gold = [{"chunk_id": "g1", "file_name": "a.pdf", "text": gold_text}]
    hits = [{"chunk_id": "x", "file_name": "a.pdf", "text": around},
            {"chunk_id": "y", "file_name": "b.pdf", "text": inside}]  # right text, wrong file
    assert canonical_ids(hits, gold, "overlap") == ["g1", "y"]
    assert canonical_ids(hits, gold, "chunk") == ["x", "y"]
