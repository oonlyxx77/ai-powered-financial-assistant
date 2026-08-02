"""News producer.

Fetches news for a set of tickers using a news Tool (fake or real Finnhub) and
publishes each article to the bus. Runs on a schedule in production; here it's a
callable you invoke (a loop/cron/worker drives it).
"""
from __future__ import annotations

from ..tools.base import Tool
from .bus import StreamBus
from .messages import document_to_bytes


class NewsProducer:
    def __init__(self, bus: StreamBus, source: Tool, topic: str) -> None:
        self._bus = bus
        self._source = source
        self._topic = topic

    def poll_and_publish(self, tickers: list[str]) -> int:
        """Fetch news for each ticker and publish. Returns messages published."""
        published = 0
        for ticker in tickers:
            result = self._source.fetch(ticker)  # never raises (base wraps errors)
            if not result.ok:
                continue
            for doc in result.documents:
                self._bus.publish(self._topic, key=doc.ticker, value=document_to_bytes(doc))
                published += 1
        return published
