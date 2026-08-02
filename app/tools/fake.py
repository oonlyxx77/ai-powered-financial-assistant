"""Offline fake tools — deterministic, no network, no keys.

- FakeFilingsTool : returns the local sample filing sections as Documents
                    (reuses data_sources — the same text as Phase 0/1).
- FakeNewsTool    : returns a few canned recent-news Documents per ticker.
                    News is TEXT, so it flows into RAG alongside filings.
- FakeMarketTool  : returns a canned MarketSnapshot (structured data).

Every fake takes `fail=True` to simulate an outage, so we can test that the
report degrades gracefully instead of crashing.
"""
from __future__ import annotations

from ..data_sources import load_documents_for_ticker
from ..types import Document
from .base import MarketSnapshot, Tool, ToolResult

# Canned "recent news" per ticker. Each item becomes one Document (text -> RAG).
_FAKE_NEWS: dict[str, list[str]] = {
    "AAPL": [
        "Apple expands India manufacturing to diversify away from China, reports say.",
        "EU regulators press Apple on App Store rules under the Digital Markets Act.",
        "Analysts eye new on-device AI features as a potential iPhone upgrade catalyst.",
    ],
    "MSFT": [
        "Microsoft ramps data-center capacity to meet surging AI demand.",
        "EU scrutinizes bundling of Teams with Office in ongoing review.",
        "Investors focus on Azure growth rate and Copilot adoption metrics.",
    ],
    "NVDA": [
        "Demand for NVIDIA's most advanced AI accelerators continues to exceed supply.",
        "China export restrictions on advanced chips tightened, then partially eased.",
        "Large customers reportedly developing in-house AI chips, a long-term threat.",
    ],
    "JPM": [
        "Analysts weigh JPMorgan's net interest income trajectory as rates shift.",
        "Bank sets aside larger loan-loss reserves, signaling consumer-credit caution.",
        "Regulators debate higher capital requirements for the largest banks.",
    ],
}

_FAKE_MARKET: dict[str, MarketSnapshot] = {
    "AAPL": MarketSnapshot("AAPL", price=225.0, pe_ratio=34.0, market_cap="3.4T",
                           week52_range="164 - 237", note="Premium multiple on Services growth."),
    "MSFT": MarketSnapshot("MSFT", price=430.0, pe_ratio=36.0, market_cap="3.2T",
                           week52_range="360 - 468", note="Valuation tied to Azure growth."),
    "NVDA": MarketSnapshot("NVDA", price=120.0, pe_ratio=55.0, market_cap="3.0T",
                           week52_range="66 - 140", note="High multiple; very volatile around AI news."),
    "JPM": MarketSnapshot("JPM", price=205.0, pe_ratio=12.0, market_cap="580B",
                          week52_range="160 - 220", note="Valued on book value and ROE, not growth."),
}


class FakeFilingsTool(Tool):
    name = "filings"

    def __init__(self, data_dir: str, fail: bool = False) -> None:
        self._data_dir = data_dir
        self._fail = fail

    def _fetch(self, ticker: str) -> ToolResult:
        if self._fail:
            raise RuntimeError("simulated filings outage")
        docs = load_documents_for_ticker(ticker, self._data_dir)
        return ToolResult(tool=self.name, ok=True, documents=docs)


class FakeNewsTool(Tool):
    name = "news"

    def __init__(self, fail: bool = False) -> None:
        self._fail = fail

    def _fetch(self, ticker: str) -> ToolResult:
        if self._fail:
            raise RuntimeError("simulated news API outage")
        ticker = ticker.upper()
        headlines = _FAKE_NEWS.get(ticker, [f"No recent headlines available for {ticker}."])
        docs = [
            Document(
                text=h,
                source=f"{ticker} — News {i + 1}",
                ticker=ticker,
            )
            for i, h in enumerate(headlines)
        ]
        return ToolResult(tool=self.name, ok=True, documents=docs)


class FakeMarketTool(Tool):
    name = "market"

    def __init__(self, fail: bool = False) -> None:
        self._fail = fail

    def _fetch(self, ticker: str) -> ToolResult:
        if self._fail:
            raise RuntimeError("simulated market data outage")
        ticker = ticker.upper()
        snap = _FAKE_MARKET.get(ticker, MarketSnapshot(ticker, note="No market data available."))
        return ToolResult(tool=self.name, ok=True, market=snap)
