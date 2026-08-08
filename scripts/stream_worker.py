"""Streaming worker for real Kafka (or the in-memory bus for a dry run).

Usage:
    python -m scripts.stream_worker producer   # fetch news -> publish to Kafka
    python -m scripts.stream_worker consumer   # consume -> ingest into live index

Set STREAM_PROVIDER=kafka and KAFKA_BOOTSTRAP_SERVERS=localhost:9092 (see
docker-compose.kafka.yml). With NEWS_PROVIDER=real + FINNHUB_API_KEY the producer
publishes real Finnhub headlines.

Note: producer and consumer are separate processes and (with the in-memory bus)
do NOT share state — the in-memory bus is only meaningful within one process, so
use STREAM_PROVIDER=kafka to run them separately. This script is mainly for the
real-Kafka path; the offline demo (scripts/stream_demo.py) shows the flow in one
process.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import get_settings
from app.providers import make_embedder
from app.streaming import LiveNewsIndex, NewsIngestConsumer, NewsProducer, make_bus
from app.tools import make_tools


def _news_tool(settings):
    for t in make_tools(settings):
        if t.name == "news":
            return t
    raise RuntimeError("no news tool configured")


def run_producer(settings) -> None:
    bus = make_bus(settings)
    tickers = [t.strip().upper() for t in settings.stream_tickers.split(",") if t.strip()]
    producer = NewsProducer(bus, _news_tool(settings), settings.news_topic)
    print(f"[producer] publishing news for {tickers} to '{settings.news_topic}' "
          f"every 60s (Ctrl-C to stop)")
    try:
        while True:
            n = producer.poll_and_publish(tickers)
            print(f"[producer] published {n} article(s)")
            time.sleep(60)
    finally:
        bus.close()


def run_consumer(settings) -> None:
    bus = make_bus(settings)
    index = LiveNewsIndex(make_embedder(settings), settings)
    consumer = NewsIngestConsumer(bus, index, settings.news_topic)
    print(f"[consumer] ingesting from '{settings.news_topic}' (Ctrl-C to stop)")
    try:
        while True:
            n = consumer.run_once()
            if n:
                print(f"[consumer] ingested {n} doc(s)")
            else:
                time.sleep(2)
    finally:
        bus.close()


if __name__ == "__main__":
    role = sys.argv[1] if len(sys.argv) > 1 else ""
    settings = get_settings()
    if role == "producer":
        run_producer(settings)
    elif role == "consumer":
        run_consumer(settings)
    else:
        print("usage: python -m scripts.stream_worker [producer|consumer]")
        sys.exit(1)
