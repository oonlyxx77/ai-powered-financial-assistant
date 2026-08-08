"""Offline streaming demo (in-memory bus, no Kafka).

Shows the core Phase 3 idea: news that arrives AFTER the planner exists becomes
retrievable in the very next report.

Run:  python -m scripts.stream_demo
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import Settings
from app.planner import ResearchPlanner
from app.providers.embeddings import FakeEmbedder
from app.streaming import InMemoryStreamBus, LiveNewsIndex, NewsIngestConsumer, document_to_bytes
from app.types import Document

s = Settings(provider_mode="fake", data_dir="data")
bus = InMemoryStreamBus()
index = LiveNewsIndex(FakeEmbedder(), s)
consumer = NewsIngestConsumer(bus, index, s.news_topic)
planner = ResearchPlanner(s, live_index=index)

print("1) Ask about AAPL BEFORE any breaking news is streamed:")
r0 = planner.research("Any breaking teleportationchip news for AAPL?")
print("   teleportationchip in report?",
      any("teleportationchip" in rc.chunk.text for rc in r0.retrieved), "\n")

print("2) A breaking news item arrives on the stream...")
bus.publish(
    s.news_topic,
    key="AAPL",
    value=document_to_bytes(Document(
        text="BREAKING: Apple unveils a teleportationchip, analysts stunned.",
        source="AAPL — News: Wire",
        ticker="AAPL",
    )),
)
ingested = consumer.run_once()
print(f"   consumer ingested {ingested} doc(s) into the live index\n")

print("3) Ask again AFTER ingestion — same running planner:")
r1 = planner.research("Any breaking teleportationchip news for AAPL?")
print("   teleportationchip in report?",
      any("teleportationchip" in rc.chunk.text for rc in r1.retrieved))
print("\nThe fresh item was retrievable on the second call without restarting "
      "anything — that's live streaming ingestion.")
