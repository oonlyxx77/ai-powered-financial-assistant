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
    all_docs = []
    for ticker in tickers:
        all_docs.extend(load_documents_for_ticker(ticker, settings.data_dir))
    return build_corpus_from_documents(all_docs, settings, embedder)


def build_corpus_from_documents(
    documents: list, settings: Settings, embedder: Embedder
) -> tuple[list[Chunk], VectorStore]:
    """Build a searchable corpus from already-loaded Documents (e.g. from tools).
    Same path as build_corpus, but the caller supplies the documents."""
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(
                doc,
                size=settings.chunk_size_chars,
                overlap=settings.chunk_overlap_chars,
            )
        )

    store = make_vector_store(settings)
    if all_chunks:
        vectors = embedder.embed([c.text for c in all_chunks])
        for chunk, vec in zip(all_chunks, vectors):
            chunk.embedding = vec
        store.add(all_chunks)
    return all_chunks, store
