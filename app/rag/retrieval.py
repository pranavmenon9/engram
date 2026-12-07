"""Retrieval strategies: dense, hybrid (dense + BM25), and hybrid + cross-encoder rerank.

Why each piece exists:
- Dense (embedding) search understands meaning but can miss exact terms such as a model name,
  a number or an acronym. BM25 (keyword search) is the opposite, so we run both.
- Reciprocal Rank Fusion (RRF) merges the two ranked lists using only the ranks, so we never
  have to compare a cosine score with a BM25 score (they are on different scales).
- A cross-encoder reads the question and one passage TOGETHER, which is slower but much more
  accurate than comparing two separate embeddings. So it only re-scores a short candidate list.
- Isolation: the keyword index is built per (user, workspace) from `store.all_chunks`, which
  applies the same user/workspace filter as vector search. One user's index never holds another's text.
"""
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

MODES = ("dense", "hybrid", "hybrid_rerank")
RRF_K = 60  # standard constant from the RRF paper; damps the advantage of rank 1 over rank 2


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. Keeping it this simple makes BM25 easy to explain."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Keyword index over a list of chunks (each a dict with 'text' and 'chunk_id')."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks]) if chunks else None

    def search(self, query: str, top_n: int) -> list[dict]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_n]
        return [{**self.chunks[i], "score": float(scores[i])} for i in order if scores[i] > 0]


def rrf_fuse(rankings: list[list[dict]], top_n: int) -> list[dict]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (RRF_K + rank). Ranks start at 1."""
    fused: dict[str, float] = {}
    by_id: dict[str, dict] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            fused[hit["chunk_id"]] = fused.get(hit["chunk_id"], 0.0) + 1.0 / (RRF_K + rank)
            by_id.setdefault(hit["chunk_id"], hit)
    best = sorted(fused, key=fused.get, reverse=True)[:top_n]
    return [{**by_id[cid], "score": fused[cid]} for cid in best]


class Reranker:
    """BGE cross-encoder, loaded on first use (the model is large, so tests never load it)."""

    def __init__(self, model_name: str):
        self.model_name, self._model = model_name, None

    def rerank(self, query: str, hits: list[dict], top_k: int) -> list[dict]:
        if not hits:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device="cpu", max_length=512)
        scores = self._model.predict([(query, h["text"]) for h in hits])
        ranked = sorted(zip(hits, scores), key=lambda p: p[1], reverse=True)[:top_k]
        return [{**h, "score": float(s)} for h, s in ranked]


class Retriever:
    def __init__(self, store, embedder, mode: str = "dense", reranker=None, candidates: int = 20):
        if mode not in MODES:
            raise ValueError(f"unknown retrieval mode {mode!r}, expected one of {MODES}")
        self.store, self.embedder, self.mode = store, embedder, mode
        self.reranker, self.candidates = reranker, candidates
        self._bm25: dict[tuple[str, str], tuple[int, BM25Index]] = {}

    def _keyword_index(self, user_id: str, workspace: str) -> BM25Index:
        """Rebuilt only when the store has been written to since the index was made."""
        key = (user_id, workspace)
        cached = self._bm25.get(key)
        if cached and cached[0] == self.store.version:
            return cached[1]
        index = BM25Index(self.store.all_chunks(user_id=user_id, workspace=workspace))
        self._bm25[key] = (self.store.version, index)
        return index

    def search(self, *, user_id: str, workspace: str, query: str, top_k: int = 5) -> list[dict]:
        n = max(self.candidates, top_k)
        dense = self.store.search(user_id=user_id, workspace=workspace,
                                  query_vector=self.embedder.embed_query(query),
                                  top_k=top_k if self.mode == "dense" else n)
        if self.mode == "dense":
            return dense
        keyword = self._keyword_index(user_id, workspace).search(query, n)
        if self.mode == "hybrid":
            return rrf_fuse([dense, keyword], top_k)
        fused = rrf_fuse([dense, keyword], n)
        return self.reranker.rerank(query, fused, top_k)


def build_retriever(store, embedder, settings, mode: str | None = None) -> Retriever:
    mode = mode or settings.retrieval_mode
    reranker = Reranker(settings.reranker_model) if mode == "hybrid_rerank" else None
    return Retriever(store, embedder, mode, reranker, settings.rerank_candidates)


@lru_cache
def get_retriever() -> Retriever:
    """The app-wide retriever, using the mode chosen in settings (RETRIEVAL_MODE)."""
    from app.ingestion.embedder import get_embedder
    from app.ingestion.store import get_store
    from app.config import get_settings

    return build_retriever(get_store(), get_embedder(), get_settings())
