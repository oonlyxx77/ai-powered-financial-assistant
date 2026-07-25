"""Retrieval strategies — the core of Phase 1.

Phase 0 called `vector_store.search()` directly. That's fine for one strategy,
but to *compare* strategies (and prove one is better) we need them behind a
common interface so the pipeline and the eval harness can swap them freely:

    Retriever                       interface: retrieve(query, k) -> [RetrievedChunk]
      ├── DenseRetriever            embed the query, cosine search (Phase 0's method)
      ├── KeywordRetriever          BM25 lexical search (exact terms, tickers, numbers)
      ├── HybridRetriever           fuse several retrievers via reciprocal rank fusion
      └── RerankingRetriever        wrap a retriever, re-order its top candidates

Why each exists:
  - Dense catches meaning ("supply chain problems" ~ "logistics disruption").
  - Keyword catches exact tokens dense models fumble (tickers, "10-K", "Azure").
  - Hybrid gets the best of both; RRF fuses rankings without tuning score scales.
  - Reranking uses a slower, more precise model on a short candidate list.

Phase 1's whole point is to MEASURE the lift each one gives (see eval/).

NOTE: the reranker here is a lexical stand-in so everything runs offline. In
real use you swap in a cross-encoder reranker — same interface, one class.
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections import Counter

from .providers.embeddings import Embedder
from .providers.vectorstore import VectorStore
from .types import Chunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
class DenseRetriever(Retriever):
    """Embed the query, cosine-search the vector store. (Phase 0's approach.)"""

    def __init__(self, embedder: Embedder, vector_store: VectorStore) -> None:
        self._embedder = embedder
        self._store = vector_store

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        qv = self._embedder.embed([query])[0]
        return self._store.search(qv, k)


# ---------------------------------------------------------------------------
class KeywordRetriever(Retriever):
    """Classic BM25 lexical ranking over the chunk texts.

    BM25 scores a chunk by how often the query's terms appear in it, weighted so
    that rare terms count more (idf) and long chunks don't win just by length.
    It has no notion of meaning — but it nails exact tokens like 'Azure' or 'CUDA'
    that a dense model can smear together.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self._chunks = chunks
        self._k1 = k1
        self._b = b
        self._docs = [_tokenize(c.text) for c in chunks]
        self._doc_len = [len(d) for d in self._docs]
        self._avgdl = (sum(self._doc_len) / len(self._docs)) if self._docs else 0.0
        self._tf = [Counter(d) for d in self._docs]
        self._idf = self._compute_idf()

    def _compute_idf(self) -> dict[str, float]:
        n = len(self._docs)
        df: Counter[str] = Counter()
        for d in self._docs:
            for term in set(d):
                df[term] += 1
        idf: dict[str, float] = {}
        for term, freq in df.items():
            # BM25 idf with +0.5 smoothing
            idf[term] = math.log(1 + (n - freq + 0.5) / (freq + 0.5))
        return idf

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        q_terms = _tokenize(query)
        scores: list[float] = []
        for i in range(len(self._chunks)):
            score = 0.0
            tf = self._tf[i]
            dl = self._doc_len[i]
            for term in q_terms:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self._k1 * (
                    1 - self._b + self._b * (dl / self._avgdl if self._avgdl else 0)
                )
                score += idf * (freq * (self._k1 + 1)) / denom
            scores.append(score)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


# ---------------------------------------------------------------------------
class HybridRetriever(Retriever):
    """Fuse several retrievers with Reciprocal Rank Fusion (RRF).

    RRF ignores each retriever's raw score scale (dense cosine vs BM25 are not
    comparable) and fuses by RANK instead: a chunk's fused score is the sum over
    retrievers of 1 / (rrf_k + rank). Simple, tuning-free, and hard to beat.
    """

    def __init__(
        self, retrievers: list[Retriever], fetch_k: int = 20, rrf_k: int = 60
    ) -> None:
        self._retrievers = retrievers
        self._fetch_k = fetch_k
        self._rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        fused: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}
        for r in self._retrievers:
            results = r.retrieve(query, self._fetch_k)
            for rank, rc in enumerate(results, start=1):
                cid = rc.chunk.id
                chunk_by_id[cid] = rc.chunk
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self._rrf_k + rank)
        ranked_ids = sorted(fused, key=lambda cid: -fused[cid])[:k]
        return [
            RetrievedChunk(chunk=chunk_by_id[cid], score=fused[cid])
            for cid in ranked_ids
        ]


# ---------------------------------------------------------------------------
class Reranker(ABC):
    @abstractmethod
    def rescore(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        raise NotImplementedError


class LexicalReranker(Reranker):
    """Offline stand-in for a cross-encoder reranker.

    Scores each candidate by weighted term overlap with the query — a DIFFERENT
    signal than the embedder, so it can meaningfully re-order candidates. In
    production you replace this with a real cross-encoder (query+chunk fed
    together into a model that outputs a relevance score); the interface is
    identical, so nothing else changes.
    """

    def rescore(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        q_terms = set(_tokenize(query))
        rescored: list[RetrievedChunk] = []
        for rc in candidates:
            doc_terms = _tokenize(rc.chunk.text)
            if not doc_terms:
                score = 0.0
            else:
                overlap = sum(1 for t in doc_terms if t in q_terms)
                # precision-ish: reward overlap density, not just raw count
                score = overlap / math.sqrt(len(doc_terms))
            rescored.append(RetrievedChunk(chunk=rc.chunk, score=score))
        rescored.sort(key=lambda rc: -rc.score)
        return rescored


class RerankingRetriever(Retriever):
    """Decorator: fetch a wide candidate list from a base retriever, then rerank."""

    def __init__(self, base: Retriever, reranker: Reranker, fetch_k: int = 20) -> None:
        self._base = base
        self._reranker = reranker
        self._fetch_k = fetch_k

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        candidates = self._base.retrieve(query, self._fetch_k)
        reranked = self._reranker.rescore(query, candidates)
        return reranked[:k]


# ---------------------------------------------------------------------------
def make_retriever(
    strategy: str,
    *,
    embedder: Embedder,
    vector_store: VectorStore,
    chunks: list[Chunk],
    fetch_k: int = 20,
    rrf_k: int = 60,
) -> Retriever:
    """Build a retriever by name. The ONE place strategy selection lives."""
    dense = DenseRetriever(embedder, vector_store)
    keyword = KeywordRetriever(chunks)

    if strategy == "dense":
        return dense
    if strategy == "keyword":
        return keyword
    if strategy == "hybrid":
        return HybridRetriever([dense, keyword], fetch_k=fetch_k, rrf_k=rrf_k)
    if strategy == "hybrid_rerank":
        hybrid = HybridRetriever([dense, keyword], fetch_k=fetch_k, rrf_k=rrf_k)
        return RerankingRetriever(hybrid, LexicalReranker(), fetch_k=fetch_k)
    raise ValueError(f"unknown retrieval strategy: {strategy!r}")
