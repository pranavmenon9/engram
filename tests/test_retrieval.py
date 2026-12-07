import pytest

from app.ingestion.chunker import Chunk
from app.rag.retrieval import BM25Index, Retriever, rrf_fuse, tokenize


def add(store, embedder, user, ws, doc, texts):
    chunks = [Chunk(t, None, "s", i) for i, t in enumerate(texts)]
    store.add_chunks(user_id=user, workspace=ws, doc_id=f"{user}-{ws}-{doc}", file_name=doc,
                     chunks=chunks, vectors=embedder.embed_documents(texts))


class FakeReranker:
    """Scores a passage by how many words of the question it contains."""
    def rerank(self, query, hits, top_k):
        words = set(tokenize(query))
        scored = [{**h, "score": float(len(words & set(tokenize(h["text"]))))} for h in hits]
        return sorted(scored, key=lambda h: h["score"], reverse=True)[:top_k]


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("BERT-Base, 110M params!") == ["bert", "base", "110m", "params"]


def test_bm25_finds_exact_rare_term():
    # BM25's IDF is zero for a term found in half of a 2-chunk corpus, so use a few chunks
    idx = BM25Index([{"chunk_id": "a", "text": "general talk about models"},
                     {"chunk_id": "c", "text": "notes on training and data"},
                     {"chunk_id": "d", "text": "an overview of evaluation"},
                     {"chunk_id": "b", "text": "the xyzzy protocol is described here"}])
    assert idx.search("xyzzy", 3)[0]["chunk_id"] == "b"
    assert idx.search("nothing matches qqq", 3) == []  # zero-score chunks are dropped


def test_bm25_on_empty_index():
    assert BM25Index([]).search("anything", 3) == []


def test_rrf_rewards_agreement_between_lists():
    dense = [{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}]
    keyword = [{"chunk_id": "b"}, {"chunk_id": "x"}]
    fused = rrf_fuse([dense, keyword], 4)
    assert fused[0]["chunk_id"] == "b"  # rank 2 + rank 1 beats rank 1 in only one list
    assert {h["chunk_id"] for h in fused} == {"a", "b", "c", "x"}


def test_rrf_respects_top_n():
    assert len(rrf_fuse([[{"chunk_id": str(i)} for i in range(10)]], 4)) == 4


def test_unknown_mode_is_rejected(store, embedder):
    with pytest.raises(ValueError):
        Retriever(store, embedder, "nonsense")


def test_hybrid_recovers_exact_term_that_dense_misses(store, embedder):
    add(store, embedder, "u", "w", "a.md", [f"filler paragraph number {i} about nothing" for i in range(30)]
        + ["the zorblax parameter controls decay"])
    r = Retriever(store, embedder, "hybrid")
    hits = r.search(user_id="u", workspace="w", query="zorblax", top_k=3)
    assert any("zorblax" in h["text"] for h in hits)


def test_hybrid_rerank_uses_reranker_order(store, embedder):
    add(store, embedder, "u", "w", "a.md", ["cats sleep a lot", "dogs bark loudly at night",
                                            "dogs and cats can live together"])
    r = Retriever(store, embedder, "hybrid_rerank", FakeReranker(), candidates=10)
    hits = r.search(user_id="u", workspace="w", query="dogs and cats", top_k=2)
    assert hits[0]["text"] == "dogs and cats can live together" and len(hits) == 2


@pytest.mark.parametrize("mode", ["dense", "hybrid", "hybrid_rerank"])
def test_every_mode_is_isolated_per_user_and_workspace(store, embedder, mode):
    add(store, embedder, "alice", "w1", "a.md", ["alice secret wombat budget"])
    add(store, embedder, "bob", "w1", "b.md", ["bob public report"])
    add(store, embedder, "alice", "w2", "c.md", ["alice other workspace wombat"])
    r = Retriever(store, embedder, mode, FakeReranker() if mode == "hybrid_rerank" else None)
    hits = r.search(user_id="bob", workspace="w1", query="wombat budget", top_k=5)
    assert all(h["user_id"] == "bob" and h["workspace"] == "w1" for h in hits)
    assert all("wombat" not in h["text"] for h in hits)


def test_keyword_index_refreshes_after_new_upload(store, embedder):
    r = Retriever(store, embedder, "hybrid")
    add(store, embedder, "u", "w", "a.md", ["first document about apples"])
    before = r.search(user_id="u", workspace="w", query="quasar", top_k=3)
    assert not any("quasar" in h["text"] for h in before)
    add(store, embedder, "u", "w", "b.md", ["second document about a quasar"])
    hits = r.search(user_id="u", workspace="w", query="quasar", top_k=3)
    assert any("quasar" in h["text"] for h in hits)  # the cached index was rebuilt


def test_all_chunks_requires_user_and_workspace(store):
    with pytest.raises(ValueError):
        store.all_chunks(user_id="", workspace="w")


def test_store_survives_concurrent_writers_and_readers(store, embedder):
    """Embedded Qdrant crashed with two ingest threads; the store lock serialises access."""
    from concurrent.futures import ThreadPoolExecutor

    def work(i):
        add(store, embedder, "u", "w", f"d{i}.md", [f"document {i} paragraph {j}" for j in range(20)])
        store.search(user_id="u", workspace="w", query_vector=embedder.embed_query("paragraph"), top_k=3)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, range(8)))
    assert len(store.all_chunks(user_id="u", workspace="w")) == 160
