"""Tests for Phase 3 Checkpoint 2: cost tracking, latency, caching.

The key test is test_cache_hit_records_no_cost: caching wraps metering, so a
cache hit must NOT record usage — that's what proves caching saves money.

Run:  python -m tests.test_observability   (or via pytest)
"""
from __future__ import annotations

from app.config import Settings
from app.observability import (
    InMemoryCache,
    LatencyTracker,
    MetricsRegistry,
    UsageMeter,
    estimate_tokens,
    instrument_embedder,
    instrument_llm,
)
from app.observability.cache import MISS
from app.observability.wrappers import CachingTool
from app.planner import ResearchPlanner
from app.providers.embeddings import Embedder, FakeEmbedder
from app.providers.llm import LLM
from app.tools.fake import FakeNewsTool


# --- spies to count real calls ----------------------------------------------
class SpyEmbedder(Embedder):
    def __init__(self) -> None:
        self.calls = 0
        self._inner = FakeEmbedder()

    def embed(self, texts):
        self.calls += 1
        return self._inner.embed(texts)


class SpyLLM(LLM):
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, system, user):
        self.calls += 1
        return "drafted report"


# --- cost -------------------------------------------------------------------
def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 40) == 10


def test_usage_meter_cost() -> None:
    m = UsageMeter()
    m.record("llm", "gpt-4o-mini", input_tokens=1_000_000, output_tokens=1_000_000)
    # 0.15 + 0.60 per 1M in/out
    assert abs(m.cost_usd() - 0.75) < 1e-9
    assert m.total_tokens() == 2_000_000


def test_unknown_model_is_free() -> None:
    m = UsageMeter()
    m.record("llm", "fake", input_tokens=999, output_tokens=999)
    assert m.cost_usd() == 0.0


# --- latency ----------------------------------------------------------------
def test_latency_tracker_and_registry() -> None:
    reg = MetricsRegistry()
    t = LatencyTracker(reg)
    with t.stage("retrieve"):
        pass
    assert "retrieve" in t.stages()
    assert t.total_ms() >= 0
    assert reg.percentiles("retrieve")["count"] == 1


def test_registry_percentiles() -> None:
    reg = MetricsRegistry()
    for ms in [10, 20, 30, 40, 100]:
        reg.record("gen", ms)
    p = reg.percentiles("gen")
    assert p["count"] == 5
    assert p["p50"] == 30  # nearest-rank: ceil(0.5*5)=3 -> 3rd value
    assert p["p95"] == 100


# --- cache ------------------------------------------------------------------
def test_cache_get_set_and_miss() -> None:
    c = InMemoryCache()
    assert c.get("x") is MISS
    c.set("x", 42)
    assert c.get("x") == 42
    assert c.stats()["hits"] == 1


def test_cache_lru_eviction() -> None:
    c = InMemoryCache(maxsize=2)
    c.set("a", 1)
    c.set("b", 2)
    c.set("c", 3)  # evicts "a" (LRU)
    assert c.get("a") is MISS
    assert c.get("b") == 2 and c.get("c") == 3


def test_caching_embedder_dedupes_calls() -> None:
    spy = SpyEmbedder()
    meter = UsageMeter()
    cache = InMemoryCache()
    emb = instrument_embedder(spy, meter, cache, "fake")
    emb.embed(["hello"])
    emb.embed(["hello"])  # cache hit -> inner not called again
    assert spy.calls == 1


def test_caching_llm_dedupes_calls() -> None:
    spy = SpyLLM()
    meter = UsageMeter()
    cache = InMemoryCache()
    llm = instrument_llm(spy, meter, cache, "fake")
    a = llm.generate("sys", "user")
    b = llm.generate("sys", "user")
    assert a == b and spy.calls == 1


def test_cache_hit_records_no_cost() -> None:
    """The important one: caching wraps metering, so a hit records no usage."""
    spy = SpyLLM()
    meter = UsageMeter()
    cache = InMemoryCache()
    llm = instrument_llm(spy, meter, cache, "gpt-4o-mini")
    llm.generate("sys", "user")           # miss -> 1 usage event
    events_after_miss = len(meter.events)
    llm.generate("sys", "user")           # hit -> no new usage
    assert len(meter.events) == events_after_miss == 1


def test_caching_tool_ttl() -> None:
    now = [1000.0]
    tool = CachingTool(FakeNewsTool(), InMemoryCache(), ttl_seconds=60, clock=lambda: now[0])
    r1 = tool.fetch("AAPL")
    now[0] += 30  # within TTL -> cached
    r2 = tool.fetch("AAPL")
    assert r1 is r2
    now[0] += 100  # past TTL -> refetched (new object)
    r3 = tool.fetch("AAPL")
    assert r3 is not r1


# --- planner integration ----------------------------------------------------
def test_planner_attaches_cost_and_latency() -> None:
    p = ResearchPlanner(Settings(provider_mode="fake", data_dir="data"))
    report = p.research("research Apple")
    assert report.cost_usd is not None and report.cost_usd >= 0
    assert report.tokens is not None and report.tokens > 0
    assert "total" in report.latency_ms
    for stage in ["gather", "index", "retrieve", "generate", "faithfulness"]:
        assert stage in report.latency_ms
    assert "cost:" in report.markdown  # footer surfaces it


def test_planner_registry_accumulates_across_requests() -> None:
    p = ResearchPlanner(Settings(provider_mode="fake", data_dir="data"))
    p.research("AAPL")
    p.research("MSFT")
    assert p.metrics.percentiles("generate")["count"] == 2


if __name__ == "__main__":
    import sys

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    sys.exit(0 if passed == len(tests) else 1)
