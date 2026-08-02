"""News ingest consumer.

Polls the bus and ingests each streamed Document into the LiveNewsIndex
(chunk -> embed -> upsert). In production this runs as a long-lived worker; here
`run_once` drains what's available so it's easy to test and demo.
"""
from __future__ import annotations

from .bus import StreamBus
from .index import LiveNewsIndex
from .messages import document_from_bytes


class NewsIngestConsumer:
    def __init__(self, bus: StreamBus, index: LiveNewsIndex, topic: str) -> None:
        self._bus = bus
        self._index = index
        self._topic = topic

    def run_once(self, max_messages: int = 200) -> int:
        """Drain up to max_messages and ingest them. Returns docs ingested."""
        raw = self._bus.poll(self._topic, max_messages=max_messages)
        docs = [document_from_bytes(b) for b in raw]
        if docs:
            self._index.ingest(docs)
        return len(docs)

    def run_forever(self, poll_interval: float = 2.0) -> None:  # pragma: no cover
        """Long-lived worker loop (used with real Kafka)."""
        import time

        while True:
            n = self.run_once()
            if n == 0:
                time.sleep(poll_interval)
