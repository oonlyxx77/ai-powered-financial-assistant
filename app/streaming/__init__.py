"""Streaming package: factory + re-exports."""
from __future__ import annotations

from ..config import Settings
from .bus import InMemoryStreamBus, KafkaStreamBus, StreamBus
from .consumer import NewsIngestConsumer
from .index import LiveNewsIndex
from .messages import document_from_bytes, document_to_bytes
from .producer import NewsProducer

__all__ = [
    "StreamBus",
    "InMemoryStreamBus",
    "KafkaStreamBus",
    "NewsProducer",
    "NewsIngestConsumer",
    "LiveNewsIndex",
    "document_to_bytes",
    "document_from_bytes",
    "make_bus",
]


def make_bus(settings: Settings) -> StreamBus:
    if settings.stream_provider == "kafka":
        return KafkaStreamBus(settings.kafka_bootstrap_servers)
    return InMemoryStreamBus()
