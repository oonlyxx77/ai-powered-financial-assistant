"""Build a searchable corpus from one or more tickers.

Factored out of the pipeline so BOTH the API pipeline and the eval harness build
the corpus the same way. Returns the chunk list (needed by keyword/BM25) and the
populated vector store (needed by dense retrieval).
"""
from __future__ import annotations

from .chunking import chunk_document
from .config import Settings
from .data_sources import load_documents_for_ticker
from .providers import make_vector_store
from .providers.embeddings import Embedder
from .providers.vectorstore import VectorStore
from .types import Chunk


def build_corpus(
    tickers: list[str], settings: Settings, embedder: Embedder
) -> tuple[list[Chunk], VectorStore]:
    all_chunks: list[Chunk] = []
    for ticker in tickers:
        docs = load_documents_for_ticker(ticker, settings.data_dir)
        for doc in docs:
            all_chunks.extend(
                chunk_document(
                    doc,
                    size=settings.chunk_size_chars,
                    overlap=settings.chunk_overlap_chars,
                )
            )

    vectors = embedder.embed([c.text for c in all_chunks])
    for chunk, vec in zip(all_chunks, vectors):
        chunk.embedding = vec

    store = make_vector_store(settings)
    store.add(all_chunks)
    return all_chunks, store
