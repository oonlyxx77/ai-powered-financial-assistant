"""The research planner — Phase 2's centerpiece.

Turns the project from "a RAG pipeline" into "an agentic research assistant".
The planner is a DETERMINISTIC orchestrator (a research report always needs
filings + news + market, so that flow doesn't need an LLM to decide it); the LLM
is used only where judgment genuinely varies — drafting and synthesis.

Flow for `research(ticker or question)`:
  1. resolve the ticker
  2. gather_context(ticker, tools)      -> documents (text) + market (structured)
                                           + failures (graceful degradation)
  3. build a RAG corpus from the text documents; retrieve top-k for the query
  4. represent the market snapshot as an extra citable source (structured data
     injected directly, not retrieved — but still grounded/citable)
  5. draft the report with the LLM, telling it which sources were unavailable
  6. FAITHFULNESS GATE: score the draft; attach the score; flag if low
  7. return a Report, degraded (not crashed) if any tool failed

Step 6 is the payoff: the Phase 1 faithfulness eval, reused as a runtime guard.
"""
from __future__ import annotations

import re

from . import report as report_mod
from .config import Settings, get_settings
from .indexing import build_corpus_from_documents
from .observability import (
    InMemoryCache,
    LatencyTracker,
    MetricsRegistry,
    UsageMeter,
    instrument_embedder,
    instrument_llm,
    instrument_tools,
)
from .observability.tracing import get_tracer
from .providers import make_embedder, make_llm
from .retrieval import make_retriever
from .ticker import TickerResolver
from .tools import gather_context, make_tools
from .tools.base import MarketSnapshot
from .types import Chunk, Document, Report, RetrievedChunk

DEFAULT_QUERY = (
    "business overview, growth opportunities, key risks, recent news, "
    "and market outlook"
)
FAITHFULNESS_MIN = 0.7  # below this, the report is flagged

_tracer = get_tracer("fra.planner")


class ResearchPlanner:
    def __init__(self, settings: Settings | None = None, live_index=None) -> None:
        self.settings = settings or get_settings()
        self.embedder = make_embedder(self.settings)
        self.llm = make_llm(self.settings)
        self.tools = make_tools(self.settings)
        llm_for_extraction = self.llm if self.settings.provider_mode == "openai" else None
        self.ticker_resolver = TickerResolver(llm=llm_for_extraction)
        # Phase 3: optional stream of fresh news, updated out-of-band by the
        # ingest consumer. If present, its hits are merged into retrieval.
        self.live_index = live_index

        # Phase 3 observability: caches PERSIST across requests (that's the point
        # of caching), the metrics registry accumulates p50/p95 across requests.
        self.metrics = MetricsRegistry()
        self._embed_cache = InMemoryCache(self.settings.cache_maxsize)
        self._llm_cache = InMemoryCache(self.settings.cache_maxsize)
        self._tool_cache = InMemoryCache(self.settings.cache_maxsize)
        self._embed_model = (
            self.settings.embedding_model
            if self.settings.embedding_provider == "openai"
            else self.settings.embedding_provider  # fake/local -> $0 in the price table
        )
        self._llm_model = (
            self.settings.llm_model if self.settings.provider_mode == "openai" else "fake"
        )

    def research(
        self,
        question_or_ticker: str,
        ticker: str | None = None,
        extra_documents: list[Document] | None = None,
    ) -> Report:
        # observability: one meter + timer per request; caches/registry persist
        meter = UsageMeter()
        tracker = LatencyTracker(self.metrics, tracer=_tracer)
        if self.settings.observability_enabled:
            embedder = instrument_embedder(self.embedder, meter, self._embed_cache, self._embed_model)
            llm = instrument_llm(self.llm, meter, self._llm_cache, self._llm_model)
            tools = instrument_tools(self.tools, self._tool_cache, self.settings.tool_cache_ttl_seconds)
        else:
            embedder, llm, tools = self.embedder, self.llm, self.tools

        # 1. resolve ticker
        resolved = (ticker or self.ticker_resolver.resolve(question_or_ticker) or "").upper()
        if not resolved:
            raise ValueError("Could not determine a ticker. Pass `ticker` explicitly.")

        # 2. gather external context (text + structured), degrading on failure
        with tracker.stage("gather"):
            bundle = gather_context(resolved, tools)
        documents = list(bundle.documents)
        if extra_documents:  # e.g. an uploaded PDF (checkpoint: PDF ingestion)
            documents.extend(extra_documents)

        # 3. RAG over the text documents
        with tracker.stage("index"):
            chunks, store = build_corpus_from_documents(documents, self.settings, embedder)
        retriever = make_retriever(
            self.settings.retrieval_strategy,
            embedder=embedder,
            vector_store=store,
            chunks=chunks,
            fetch_k=self.settings.fetch_k,
            rrf_k=self.settings.rrf_k,
        )
        query = self._query_for(question_or_ticker, resolved)
        with tracker.stage("retrieve"):
            retrieved = retriever.retrieve(query, k=self.settings.top_k) if chunks else []

            # merge fresh streamed news (if a live index is attached), deduping by id
            if self.live_index is not None:
                seen = {rc.chunk.id for rc in retrieved}
                for rc in self.live_index.search(query, k=self.settings.live_news_k):
                    if rc.chunk.ticker == resolved and rc.chunk.id not in seen:
                        retrieved.append(rc)
                        seen.add(rc.chunk.id)

        # 4. structured market data -> an extra citable source (injected, not retrieved)
        if bundle.market is not None:
            retrieved = retrieved + [self._market_as_source(bundle.market)]

        # 5. draft
        unavailable = self._unavailable_labels(bundle.failures)
        system, user = report_mod.build_prompt(query, retrieved, unavailable=unavailable)
        with tracker.stage("generate"):
            markdown = llm.generate(system, user)

        report = Report(
            ticker=resolved,
            question=question_or_ticker,
            markdown=markdown,
            sources=report_mod.sources_list(retrieved),
            retrieved=retrieved,
            unavailable_sources=unavailable,
            market_included=bundle.market is not None,
        )

        # 6. faithfulness gate (uses the instrumented llm so its cost is counted)
        with tracker.stage("faithfulness"):
            self._apply_faithfulness_gate(report, llm)

        # attach observability results
        report.cost_usd = meter.cost_usd()
        report.tokens = meter.total_tokens()
        report.latency_ms = {**tracker.stages(), "total": tracker.total_ms()}

        from .observability.tracing import annotate_current_span
        annotate_current_span(
            ticker=report.ticker,
            cost_usd=report.cost_usd,
            tokens=report.tokens,
            faithfulness=report.faithfulness,
            unavailable_sources=",".join(report.unavailable_sources) or "none",
        )

        # 7. append a short quality footer (demoable; also surfaces degradation)
        report.markdown += self._quality_footer(report)
        return report

    # --- helpers -----------------------------------------------------------
    def _query_for(self, question_or_ticker: str, ticker: str) -> str:
        stripped = question_or_ticker.strip().lstrip("$")
        if re.fullmatch(r"[A-Za-z]{1,5}", stripped):
            return DEFAULT_QUERY  # bare ticker -> broad research query
        return question_or_ticker

    @staticmethod
    def _market_as_source(market: MarketSnapshot) -> RetrievedChunk:
        chunk = Chunk(
            id=f"MARKET:{market.ticker}",
            text=market.to_prompt_text(),
            source=f"{market.ticker} — Market Data",
            ticker=market.ticker,
        )
        return RetrievedChunk(chunk=chunk, score=1.0)

    @staticmethod
    def _unavailable_labels(failures: list[str]) -> list[str]:
        # failures look like "news: RuntimeError: ...". Keep the tool name.
        return [f.split(":", 1)[0].strip() for f in failures]

    def _apply_faithfulness_gate(self, report: Report, llm) -> None:
        judge = self._make_judge(llm)
        # lazy import to avoid a hard app -> eval dependency at module load
        from eval.faithfulness import evaluate_report

        n_claims, n_cited, n_supported, n_dangling = evaluate_report(report, judge)
        report.faithfulness = (n_supported / n_cited) if n_cited else None
        report.citation_coverage = (n_cited / n_claims) if n_claims else None

    def _make_judge(self, llm):
        from eval.faithfulness import LexicalJudge, LLMJudge

        if self.settings.provider_mode == "openai":
            return LLMJudge(llm)
        return LexicalJudge()

    def _quality_footer(self, report: Report) -> str:
        lines = ["\n\n---\n_Report quality_"]
        if report.faithfulness is not None:
            flag = "" if report.faithfulness >= FAITHFULNESS_MIN else "  ⚠ below threshold"
            lines.append(f"- faithfulness: {report.faithfulness:.2f}{flag}")
        if report.citation_coverage is not None:
            lines.append(f"- citation coverage: {report.citation_coverage:.2f}")
        if report.unavailable_sources:
            lines.append(f"- unavailable sources: {', '.join(report.unavailable_sources)}")
        if report.cost_usd is not None:
            lines.append(f"- cost: ${report.cost_usd:.4f} ({report.tokens} tokens)")
        if report.latency_ms:
            lines.append(f"- latency: {report.latency_ms.get('total', 0):.0f} ms")
        lines.append("- _This is research tooling, not financial advice._")
        return "\n".join(lines)
