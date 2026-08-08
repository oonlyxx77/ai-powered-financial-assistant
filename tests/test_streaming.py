"""Tests for the Phase 3 streaming ingestion slice (fully offline, in-memory bus).

The point: prove the produce -> consume -> index -> retrieve loop works, that
re-delivered messages don't duplicate, and that fresh streamed news actually
shows up in a planner report.

Run:  python -m tests.test_streaming   (or via pytest)
"""
from __future__ import annotations

from app.config import Settings
from app.planner import ResearchPlanner
from app.providers.embeddings import FakeEmbedder
from app.streaming import (
    InMemoryStreamBus,
    LiveNewsIndex,
    NewsIngestConsumer,
    NewsProducer,
    document_from_bytes,
    document_to_bytes,
)
from app.tools.fake import FakeNewsTool
from app.types import Document

TOPIC = "news.raw"


def _settings() -> Settings:
    return Settings(provider_mode="fake", data_dir="data")


def test_document_roundtrip() -> None:
    doc = Document(text="hello world", source="AAPL — News 1", ticker="AAPL")
    back = document_from_bytes(document_to_bytes(doc))
    assert back.text == doc.text and back.source == doc.source and back.ticker == "AAPL"


def test_produce_consume_index_flow() -> None:
    s = _settings()
    bus = InMemoryStreamBus()
    producer = NewsProducer(bus, FakeNewsTool(), TOPIC)
    index = LiveNewsIndex(FakeEmbedder(), s)
    consumer = NewsIngestConsumer(bus, index, TOPIC)

    published = producer.poll_and_publish(["AAPL"])
    assert published >= 1
    assert bus.pending(TOPIC) == published

    ingested = consumer.run_once()
    assert ingested == published
    assert bus.pending(TOPIC) == 0  # drained

    # the streamed news is now retrievable from the live index
    hits = index.search("apple india manufacturing china", k=3)
    assert any("AAPL" == rc.chunk.ticker for rc in hits)


def test_ingest_is_idempotent() -> None:
    s = _settings()
    bus = InMemoryStreamBus()
    producer = NewsProducer(bus, FakeNewsTool(), TOPIC)
    index = LiveNewsIndex(FakeEmbedder(), s)
    consumer = NewsIngestConsumer(bus, index, TOPIC)

    producer.poll_and_publish(["AAPL"])
    consumer.run_once()
    size_after_first = len(index.store._chunks)  # type: ignore[attr-defined]

    # publish + consume the SAME news again -> upsert dedupes, no growth
    producer.poll_and_publish(["AAPL"])
    consumer.run_once()
    size_after_second = len(index.store._chunks)  # type: ignore[attr-defined]

    assert size_after_second == size_after_first


def test_consumer_noop_when_empty() -> None:
    s = _settings()
    bus = InMemoryStreamBus()
    index = LiveNewsIndex(FakeEmbedder(), s)
    consumer = NewsIngestConsumer(bus, index, TOPIC)
    assert consumer.run_once() == 0


def test_planner_merges_fresh_news() -> None:
    s = _settings()
    bus = InMemoryStreamBus()
    index = LiveNewsIndex(FakeEmbedder(), s)

    # stream a distinctive breaking-news item for AAPL
    breaking = Document(
        text="BREAKING: Apple announces a surprise quantumwidget product line today.",
        source="AAPL — News: Wire",
        ticker="AAPL",
    )
    bus.publish(TOPIC, key="AAPL", value=document_to_bytes(breaking))
    NewsIngestConsumer(bus, index, TOPIC).run_once()

    planner = ResearchPlanner(s, live_index=index)
    report = planner.research("What is the latest quantumwidget news for AAPL?")
    assert any("quantumwidget" in rc.chunk.text for rc in report.retrieved), \
        "fresh streamed news did not reach the report"


if __name__ == "__main__":
    tests = [
        ("test_document_roundtrip", test_document_roundtrip),
        ("test_produce_consume_index_flow", test_produce_consume_index_flow),
        ("test_ingest_is_idempotent", test_ingest_is_idempotent),
        ("test_consumer_noop_when_empty", test_consumer_noop_when_empty),
        ("test_planner_merges_fresh_news", test_planner_merges_fresh_news),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
