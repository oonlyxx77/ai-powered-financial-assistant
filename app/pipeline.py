"""The Phase 0 pipeline: the whole flow, wired together.

    ingest(ticker):   load docs -> chunk -> embed -> store in vector DB
    research(q):       resolve ticker -> embed query -> retrieve top-k
                       -> build prompt -> LLM -> assemble Report

This mirrors your architecture diagram, but every stage is a swappable seam:
chunking, embedder, vector store, and LLM can each be replaced without touching
this orchestration. That is what makes Phase 1 (eval + better retrieval) and
Phase 2 (planner + tools) additive rather than a rewrite.
"""
from __future__ import annotations

import re

from . import report as report_mod
from .chunking import chunk_document
from .config import Settings, get_settings
from .data_sources import load_documents_for_ticker
from .providers import make_embedder, make_llm, make_vector_store
from .types import Report


class ResearchPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = make_embedder(self.settings)
        self.vector_store = make_vector_store(self.settings)
        self.llm = make_llm(self.settings)
        self._ingested_tickers: set[str] = set()

    # --- ingestion ---------------------------------------------------------
    def ingest(self, ticker: str) -> int:
        """Load, chunk, embed, and store all documents for a ticker.
        Returns the number of chunks stored."""
        ticker = ticker.upper()
        docs = load_documents_for_ticker(ticker, self.settings.data_dir)

        all_chunks = []
        for doc in docs:
            all_chunks.extend(
                chunk_document(
                    doc,
                    size=self.settings.chunk_size_chars,
                    overlap=self.settings.chunk_overlap_chars,
                )
            )

        vectors = self.embedder.embed([c.text for c in all_chunks])
        for chunk, vec in zip(all_chunks, vectors):
            chunk.embedding = vec

        self.vector_store.add(all_chunks)
        self._ingested_tickers.add(ticker)
        return len(all_chunks)

    # --- research ----------------------------------------------------------
    def research(self, question_or_ticker: str, ticker: str | None = None) -> Report:
        resolved = ticker or self._extract_ticker(question_or_ticker)
        if resolved is None:
            raise ValueError(
                "Could not determine a ticker. Pass `ticker` explicitly."
            )
        resolved = resolved.upper()

        if resolved not in self._ingested_tickers:
            self.ingest(resolved)

        query = question_or_ticker
        [query_vec] = self.embedder.embed([query])
        retrieved = self.vector_store.search(query_vec, k=self.settings.top_k)

        system, user = report_mod.build_prompt(query, retrieved)
        markdown = self.llm.generate(system, user)

        return Report(
            ticker=resolved,
            question=question_or_ticker,
            markdown=markdown,
            sources=report_mod.sources_list(retrieved),
            retrieved=retrieved,
        )

    # --- helpers -----------------------------------------------------------
    @staticmethod
    def _extract_ticker(text: str) -> str | None:
        """Phase 0 ticker extraction: naive.
        Phase 2 replaces this with real entity resolution (company name ->
        ticker via a lookup/tool, or LLM extraction)."""
        # Look for an explicit $TICKER or an all-caps 1-5 letter token.
        m = re.search(r"\$([A-Za-z]{1,5})\b", text)
        if m:
            return m.group(1).upper()
        m = re.search(r"\b([A-Z]{1,5})\b", text)
        if m:
            return m.group(1)
        return None
