"""Tests for OpenTelemetry tracing integration (runs without otel installed).

The point: tracing must be completely safe when otel is absent/disabled (the
default), AND when a tracer is present, each planner stage must open a span.
We use a spy tracer to verify the second part without needing real otel.

Run:  python -m tests.test_tracing   (or via pytest)
"""
from __future__ import annotations

from contextlib import contextmanager

from app.config import Settings
from app.observability.latency import LatencyTracker, MetricsRegistry
from app.observability.tracing import annotate_current_span, get_tracer, setup_tracing
from app.planner import ResearchPlanner


class SpySpan:
    def __init__(self):
        self.attrs = {}

    def set_attribute(self, k, v):
        self.attrs[k] = v


class SpyTracer:
    def __init__(self):
        self.spans = []

    @contextmanager
    def start_as_current_span(self, name, *a, **k):
        span = SpySpan()
        self.spans.append(name)
        yield span


def test_get_tracer_noop_when_otel_absent() -> None:
    # otel isn't installed in CI -> get_tracer returns a usable no-op tracer
    tracer = get_tracer("test")
    with tracer.start_as_current_span("x") as span:
        span.set_attribute("k", "v")  # must not raise


def test_setup_tracing_disabled_returns_false() -> None:
    assert setup_tracing(Settings(tracing_enabled=False)) is False


def test_annotate_current_span_is_safe() -> None:
    annotate_current_span(ticker="AAPL", cost_usd=0.01)  # no active span, must not raise


def test_latency_tracker_emits_span_per_stage() -> None:
    spy = SpyTracer()
    t = LatencyTracker(MetricsRegistry(), tracer=spy)
    with t.stage("retrieve"):
        pass
    with t.stage("generate"):
        pass
    assert spy.spans == ["retrieve", "generate"]
    assert set(t.stages().keys()) == {"retrieve", "generate"}


def test_latency_tracker_without_tracer_still_times() -> None:
    t = LatencyTracker(MetricsRegistry())  # no tracer
    with t.stage("gen"):
        pass
    assert "gen" in t.stages()


def test_planner_runs_with_tracing_disabled() -> None:
    # default (tracing off) — research must work exactly as before
    p = ResearchPlanner(Settings(provider_mode="fake", data_dir="data"))
    report = p.research("research Apple")
    assert report.ticker == "AAPL" and report.cost_usd is not None


if __name__ == "__main__":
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
