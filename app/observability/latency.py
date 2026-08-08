"""Latency instrumentation.

- LatencyTracker  : per-REQUEST. `with tracker.stage("retrieval"): ...` records
                    how long each stage took; attached to the Report.
- MetricsRegistry : per-PROCESS. Accumulates samples across all requests and
                    reports p50/p95/count per stage — the "how's it performing"
                    view you'd expose at /metrics.

Percentiles use the nearest-rank method (simple, dependency-free). p50/p95 are
only meaningful across many requests; a single request just has one sample each.

Note: not thread-safe. Fine for a single-worker dev/demo; a production version
would guard the registry with a lock or use a metrics backend.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from contextlib import contextmanager


@contextmanager
def _nullspan():
    yield None


class MetricsRegistry:
    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = defaultdict(list)

    def record(self, stage: str, ms: float) -> None:
        self._samples[stage].append(ms)

    @staticmethod
    def _percentile(sorted_xs: list[float], q: float) -> float:
        if not sorted_xs:
            return 0.0
        rank = max(1, math.ceil(q * len(sorted_xs)))
        return round(sorted_xs[rank - 1], 2)

    def percentiles(self, stage: str) -> dict[str, float]:
        xs = sorted(self._samples.get(stage, []))
        return {
            "p50": self._percentile(xs, 0.50),
            "p95": self._percentile(xs, 0.95),
            "count": len(xs),
        }

    def snapshot(self) -> dict[str, dict[str, float]]:
        return {stage: self.percentiles(stage) for stage in sorted(self._samples)}


class LatencyTracker:
    def __init__(self, registry: MetricsRegistry | None = None, tracer=None) -> None:
        self._registry = registry
        self._tracer = tracer  # optional OTel tracer; each stage becomes a span
        self._stages: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        span_cm = (
            self._tracer.start_as_current_span(name)
            if self._tracer is not None
            else _nullspan()
        )
        try:
            with span_cm:
                yield
        finally:
            ms = (time.perf_counter() - start) * 1000.0
            self._stages[name] = self._stages.get(name, 0.0) + ms
            if self._registry is not None:
                self._registry.record(name, ms)

    def stages(self) -> dict[str, float]:
        return {k: round(v, 2) for k, v in self._stages.items()}

    def total_ms(self) -> float:
        return round(sum(self._stages.values()), 2)
