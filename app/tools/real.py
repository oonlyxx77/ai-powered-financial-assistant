"""Real tool stubs.

These define the SHAPE of real tools without committing to a specific vendor
(news/market API choices and free tiers change fast — pick and verify at build
time). Fill in `_fetch` with your chosen API. Until then they raise, and because
the base `fetch()` wraps errors, "real" mode simply reports each tool as
unavailable rather than crashing — graceful degradation for free.

Implementation sketch for a news tool:
    import requests  # add to requirements
    resp = requests.get(API_URL, params={"q": ticker, "apiKey": self._api_key}, timeout=10)
    resp.raise_for_status()
    articles = resp.json()["articles"]
    docs = [Document(text=a["title"] + ". " + a.get("description", ""),
                     source=f"{ticker} — News: {a['source']['name']}", ticker=ticker)
            for a in articles[:self._limit]]
    return ToolResult(tool=self.name, ok=True, documents=docs)
"""
from __future__ import annotations

from .base import Tool, ToolResult


class RealFilingsTool(Tool):
    name = "filings"

    def __init__(self, **kwargs) -> None:
        self._cfg = kwargs

    def _fetch(self, ticker: str) -> ToolResult:
        # TODO: fetch real filings (e.g. SEC EDGAR full-text) -> list[Document].
        raise NotImplementedError("wire up a filings source (e.g. SEC EDGAR)")


class RealNewsTool(Tool):
    name = "news"

    def __init__(self, api_key: str = "", limit: int = 5) -> None:
        self._api_key = api_key
        self._limit = limit

    def _fetch(self, ticker: str) -> ToolResult:
        # TODO: call your chosen news API -> list[Document]. See module docstring.
        raise NotImplementedError("wire up a news API and verify its current schema")


class RealMarketTool(Tool):
    name = "market"

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key

    def _fetch(self, ticker: str) -> ToolResult:
        # TODO: call your chosen market-data API -> MarketSnapshot.
        raise NotImplementedError("wire up a market-data API and verify its current schema")
