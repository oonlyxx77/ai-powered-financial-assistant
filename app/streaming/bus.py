"""Message bus — the decoupling layer for streaming ingestion.

Producer publishes news to a topic; consumer polls it and ingests. Same
fake/real pattern as the rest of the project:

  - InMemoryStreamBus : in-process queues. Fully offline-testable — lets us test
                        the entire produce -> consume -> index flow with no Kafka.
  - KafkaStreamBus    : real Kafka via kafka-python (lazy import). Run instructions
                        and a docker-compose are in the README.

Interface is deliberately tiny (publish / poll) so both backends implement it
cleanly and the producer/consumer code doesn't know which one it's using.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict, deque


class StreamBus(ABC):
    @abstractmethod
    def publish(self, topic: str, key: str, value: bytes) -> None:
        raise NotImplementedError

    @abstractmethod
    def poll(self, topic: str, max_messages: int = 100, timeout: float = 1.0) -> list[bytes]:
        """Return up to max_messages values, removing them from the stream."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class InMemoryStreamBus(StreamBus):
    def __init__(self) -> None:
        self._topics: dict[str, deque[bytes]] = defaultdict(deque)

    def publish(self, topic: str, key: str, value: bytes) -> None:
        self._topics[topic].append(value)

    def poll(self, topic: str, max_messages: int = 100, timeout: float = 1.0) -> list[bytes]:
        q = self._topics[topic]
        out: list[bytes] = []
        while q and len(out) < max_messages:
            out.append(q.popleft())
        return out

    def pending(self, topic: str) -> int:
        return len(self._topics[topic])


class KafkaStreamBus(StreamBus):
    """Real Kafka wrapper. Producer is created lazily on first publish; a
    consumer is created lazily per topic on first poll (with a stable group id
    so offsets are committed and messages aren't re-read)."""

    def __init__(self, bootstrap_servers: str, group_id: str = "fra-ingest") -> None:
        self._bootstrap = bootstrap_servers
        self._group_id = group_id
        self._producer = None
        self._consumers: dict[str, object] = {}

    def _get_producer(self):
        if self._producer is None:
            from kafka import KafkaProducer  # lazy import

            self._producer = KafkaProducer(bootstrap_servers=self._bootstrap)
        return self._producer

    def _get_consumer(self, topic: str):
        if topic not in self._consumers:
            from kafka import KafkaConsumer  # lazy import

            self._consumers[topic] = KafkaConsumer(
                topic,
                bootstrap_servers=self._bootstrap,
                group_id=self._group_id,
                auto_offset_reset="earliest",
                enable_auto_commit=True,
                consumer_timeout_ms=1000,
            )
        return self._consumers[topic]

    def publish(self, topic: str, key: str, value: bytes) -> None:
        self._get_producer().send(topic, key=key.encode("utf-8"), value=value)

    def poll(self, topic: str, max_messages: int = 100, timeout: float = 1.0) -> list[bytes]:
        consumer = self._get_consumer(topic)
        records = consumer.poll(timeout_ms=int(timeout * 1000), max_records=max_messages)
        out: list[bytes] = []
        for _tp, msgs in records.items():
            out.extend(m.value for m in msgs)
        return out

    def close(self) -> None:
        if self._producer is not None:
            self._producer.flush()
            self._producer.close()
        for c in self._consumers.values():
            c.close()  # type: ignore[attr-defined]
