"""A persistent, continuously-updated index of streamed news.

This is the key difference from the per-request corpus the planner builds: the
LiveNewsIndex survives across requests and is updated by the streaming consumer,
so a research call reflects news that arrived AFTER the app started.

(In production this store would be pgvector so it survives process restarts;
the in-memory store here demonstrates the pattern and is offline-testable.)
"""
from __future__ import annotations

from ..chunking import chunk_document
from ..config import Settings
from ..providers.embeddings import Embedder
from ..providers.vectorstore import InMemoryVectorStore, VectorStore
from ..types import Document, RetrievedChunk


class LiveNewsIndex:
    def __init__(
        self,
        embedder: Embedder,
        settings: Settings,
        store: VectorStore | None = None,
    ) -> None:
        self._embedder = embedder
        self._settings = settings
        self._store = store or InMemoryVectorStore()
        self._count = 0

    def ingest(self, documents: list[Document]) -> int:
        """Chunk, embed, and UPSERT documents. Idempotent by chunk id, so
        redelivered messages don't create duplicates."""
        chunks = []
        for doc in documents:
            chunks.extend(
                chunk_document(
                    doc,
                    size=self._settings.chunk_size_chars,
                    overlap=self._settings.chunk_overlap_chars,
                )
            )
        if not chunks:
            return 0
        vectors = self._embedder.embed([c.text for c in chunks])
        for chunk, vec in zip(chunks, vectors):
            chunk.embedding = vec
        self._store.upsert(chunks)
        self._count += len(chunks)
        return len(chunks)

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        [qv] = self._embedder.embed([query])
        return self._store.search(qv, k)

    @property
    def store(self) -> VectorStore:
        return self._store
