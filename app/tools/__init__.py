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


def make_tools(settings: Settings) -> list[Tool]:
    if settings.tools_provider == "real":
        return [
            RealFilingsTool(),
            RealNewsTool(api_key=settings.news_api_key),
            RealMarketTool(api_key=settings.market_api_key),
        ]
    return [
        FakeFilingsTool(data_dir=settings.data_dir),
        FakeNewsTool(),
        FakeMarketTool(),
    ]
