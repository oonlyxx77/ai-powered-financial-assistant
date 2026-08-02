"""The tool layer — Phase 2's foundation.

A "tool" fetches real external data for a ticker. Same interface+fake+real
pattern as our providers, so everything tests offline and swaps to real APIs by
changing one class.

Two ideas this layer makes concrete:

1. TWO KINDS OF CONTEXT. Not everything is RAG.
   - News and filings are TEXT -> they become `Document`s that flow into the
     vector store and are RETRIEVED (the Phase 0/1 path).
   - A market snapshot is STRUCTURED DATA (price, P/E, volatility) -> it is
     INJECTED into the prompt directly. Retrieval would only lose precision.
   `ToolResult` carries whichever kind a tool produces.

2. GRACEFUL DEGRADATION. A research report should still render if the news API
   is down. The base `fetch()` wraps `_fetch()` in try/except and returns a
   typed FAILURE result instead of raising, so one dead tool degrades the report
   (a missing section) rather than crashing it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..types import Document


@dataclass
class MarketSnapshot:
    """Structured market data — injected into the prompt, NOT retrieved."""
    ticker: str
    price: float | None = None
    pe_ratio: float | None = None
    market_cap: str | None = None
    week52_range: str | None = None
    note: str | None = None

    def to_prompt_text(self) -> str:
        parts = [f"Market snapshot for {self.ticker}:"]
        if self.price is not None:
            parts.append(f"- Price: {self.price}")
        if self.pe_ratio is not None:
            parts.append(f"- P/E ratio: {self.pe_ratio}")
        if self.market_cap:
            parts.append(f"- Market cap: {self.market_cap}")
        if self.week52_range:
            parts.append(f"- 52-week range: {self.week52_range}")
        if self.note:
            parts.append(f"- Note: {self.note}")
        return "\n".join(parts)


@dataclass
class ToolResult:
    """Uniform result. A text tool populates `documents`; a data tool populates
    `market`. On failure, ok=False and `error` explains why."""
    tool: str
    ok: bool
    documents: list[Document] = field(default_factory=list)
    market: MarketSnapshot | None = None
    error: str | None = None

    @classmethod
    def failure(cls, tool: str, error: str) -> "ToolResult":
        return cls(tool=tool, ok=False, error=error)


class Tool(ABC):
    """Base tool. Subclasses implement `_fetch`; callers use `fetch`, which can
    never raise — a broken tool returns a failure result."""

    name: str = "tool"

    @abstractmethod
    def _fetch(self, ticker: str) -> ToolResult:
        raise NotImplementedError

    def fetch(self, ticker: str) -> ToolResult:
        try:
            return self._fetch(ticker)
        except Exception as e:  # noqa: BLE001 — deliberate: tools must degrade, not crash
            return ToolResult.failure(self.name, f"{type(e).__name__}: {e}")


@dataclass
class ContextBundle:
    """Everything gathered for a ticker, split by how it will be used."""
    ticker: str
    documents: list[Document]        # text -> RAG corpus
    market: MarketSnapshot | None    # structured -> direct prompt injection
    sources_used: list[str]          # tool names that contributed
    failures: list[str]              # "toolname: error" for tools that failed


def gather_context(ticker: str, tools: list[Tool]) -> ContextBundle:
    """Run every tool, separate text from structured data, and record (not raise
    on) failures. This is what the planner will consume in the next checkpoint."""
    documents: list[Document] = []
    market: MarketSnapshot | None = None
    sources_used: list[str] = []
    failures: list[str] = []

    for tool in tools:
        result = tool.fetch(ticker)
        if not result.ok:
            failures.append(f"{result.tool}: {result.error}")
            continue
        if result.documents:
            documents.extend(result.documents)
            sources_used.append(result.tool)
        if result.market is not None:
            market = result.market
            sources_used.append(result.tool)

    return ContextBundle(
        ticker=ticker,
        documents=documents,
        market=market,
        sources_used=sources_used,
        failures=failures,
    )
