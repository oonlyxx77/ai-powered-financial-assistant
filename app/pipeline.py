"""The research pipeline, now retrieval-strategy aware (Phase 1).

Change from Phase 0: instead of calling `vector_store.search()` directly, the
pipeline builds a `Retriever` (dense / keyword / hybrid / hybrid_rerank, chosen
by settings) and calls `retriever.retrieve()`. Everything downstream is
unchanged -- swapping strategies is a config flip, and the eval harness reuses
the exact same retrievers.
"""
from __future__ import annotations

import re

from . import report as report_mod
from .config import Settings, get_settings
from .indexing import build_corpus
from .providers import make_embedder, make_llm
from .providers.vectorstore import VectorStore
from .retrieval import Retriever, make_retriever
from .types import Chunk, Report


class ResearchPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.embedder = make_embedder(self.settings)
        self.llm = make_llm(self.settings)
        self._chunks: list[Chunk] = []
        self._store: VectorStore | None = None
        self._retriever: Retriever | None = None
        self._ingested: set[str] = set()

    # --- ingestion ---------------------------------------------------------
    def ingest(self, ticker: str) -> int:
        """Ingest a ticker (idempotent) and (re)build the retriever over the
        full accumulated corpus. Returns total chunk count."""
        ticker = ticker.upper()
        self._ingested.add(ticker)
        self._chunks, self._store = build_corpus(
            sorted(self._ingested), self.settings, self.embedder
        )
        self._retriever = make_retriever(
            self.settings.retrieval_strategy,
            embedder=self.embedder,
            vector_store=self._store,
            chunks=self._chunks,
            fetch_k=self.settings.fetch_k,
            rrf_k=self.settings.rrf_k,
        )
        return len(self._chunks)

    # --- research ----------------------------------------------------------
    def research(self, question_or_ticker: str, ticker: str | None = None) -> Report:
        resolved = ticker or self._extract_ticker(question_or_ticker)
        if resolved is None:
            raise ValueError("Could not determine a ticker. Pass `ticker` explicitly.")
        resolved = resolved.upper()

        if resolved not in self._ingested or self._retriever is None:
            self.ingest(resolved)
        assert self._retriever is not None

        query = question_or_ticker
        retrieved = self._retriever.retrieve(query, k=self.settings.top_k)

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
        m = re.search(r"\$([A-Za-z]{1,5})\b", text)
        if m:
            return m.group(1).upper()
        m = re.search(r"\b([A-Z]{1,5})\b", text)
        if m:
            return m.group(1)
        return None
