"""Vector store providers.

A vector store holds chunk embeddings and answers "give me the k chunks most
similar to this query vector".

Phase 0 ships an in-memory cosine store: zero infra, perfect for tests. In
Phase 1 you add a PgVectorStore implementing this SAME interface (Postgres +
pgvector), and — because retrieval is behind the interface — you can A/B the two
and add hybrid (keyword + vector) search without touching the pipeline.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..types import Chunk, RetrievedChunk


class VectorStore(ABC):
    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None:
        """Store chunks. Each chunk must already have `.embedding` set."""
        raise NotImplementedError

    @abstractmethod
    def search(self, query_vector: list[float], k: int) -> list[RetrievedChunk]:
        raise NotImplementedError

    def upsert(self, chunks: list[Chunk]) -> None:
        """Insert-or-replace by chunk id. Default falls back to add(); stores
        used for streaming should override to dedupe (messages get redelivered)."""
        self.add(chunks)

    @abstractmethod
    def clear(self) -> None:
        raise NotImplementedError


class InMemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None  # shape (n_chunks, dim)

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            if c.embedding is None:
                raise ValueError(f"chunk {c.id} has no embedding")
        self._chunks.extend(chunks)
        self._rebuild_matrix()

    def upsert(self, chunks: list[Chunk]) -> None:
        """Insert-or-replace by chunk id (idempotent for redelivered messages)."""
        for c in chunks:
            if c.embedding is None:
                raise ValueError(f"chunk {c.id} has no embedding")
        incoming = {c.id: c for c in chunks}
        self._chunks = [c for c in self._chunks if c.id not in incoming]
        self._chunks.extend(incoming.values())
        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        if not self._chunks:
            self._matrix = None
            return
        self._matrix = np.array(
            [c.embedding for c in self._chunks], dtype=np.float32
        )

    def search(self, query_vector: list[float], k: int) -> list[RetrievedChunk]:
        if self._matrix is None or len(self._chunks) == 0:
            return []
        q = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm
        # rows are already L2-normalized by the embedder, but normalize defensively
        mat = self._matrix
        row_norms = np.linalg.norm(mat, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1.0
        mat_normed = mat / row_norms
        scores = mat_normed @ q  # cosine similarity
        top_idx = np.argsort(-scores)[:k]
        return [
            RetrievedChunk(chunk=self._chunks[i], score=float(scores[i]))
            for i in top_idx
        ]

    def clear(self) -> None:
        self._chunks = []
        self._matrix = None


# --- Phase 1 placeholder -----------------------------------------------------
# class PgVectorStore(VectorStore):
#     """Postgres + pgvector. Implement add()/search()/clear() against SQL.
#     search() becomes: ORDER BY embedding <=> :query LIMIT :k
#     Add a hybrid variant that also does full-text (ts_rank) and fuses scores."""
#     ...
