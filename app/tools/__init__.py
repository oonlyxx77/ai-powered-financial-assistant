"""Tools package: factory + re-exports.

`make_tools` is the one place that chooses fake vs real, mirroring the provider
factory. The planner (next checkpoint) will call `gather_context(ticker,
make_tools(settings))`.
"""
from __future__ import annotations

from ..config import Settings
from .base import (
    ContextBundle,
    MarketSnapshot,
    Tool,
    ToolResult,
    gather_context,
)
from .fake import FakeFilingsTool, FakeMarketTool, FakeNewsTool
from .real import RealFilingsTool, RealMarketTool, RealNewsTool

__all__ = [
    "Tool",
    "ToolResult",
    "MarketSnapshot",
    "ContextBundle",
    "gather_context",
    "make_tools",
]


def _make_filings(settings: Settings) -> Tool:
    if settings.filings_provider == "real":
        return RealFilingsTool(
            user_agent=settings.sec_user_agent, max_chars=settings.edgar_max_chars
        )
    return FakeFilingsTool(data_dir=settings.data_dir)


def _make_news(settings: Settings) -> Tool:
    if settings.news_provider == "real":
        return RealNewsTool(
            api_key=settings.finnhub_api_key or settings.news_api_key,
            lookback_days=settings.news_lookback_days,
            limit=settings.news_limit,
        )
    return FakeNewsTool()


def _make_market(settings: Settings) -> Tool:
    if settings.market_provider == "real":
        return RealMarketTool(api_key=settings.finnhub_api_key or settings.market_api_key)
    return FakeMarketTool()


def make_tools(settings: Settings) -> list[Tool]:
    return [_make_filings(settings), _make_news(settings), _make_market(settings)]
