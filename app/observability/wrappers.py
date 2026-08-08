"""Wrappers that add metering and caching to providers/tools.

Composition is deliberate: caching wraps metering wraps the real provider:

    CachingEmbedder( MeteredEmbedder( RealEmbedder ) )

On a cache HIT the inner (metered) call never runs, so no usage is recorded and
no latency accrues — the meter's total correctly reflects only real work, which
is exactly what lets you SHOW that caching saved cost.
"""
from __future__ import annotations

import hashlib
import time

from ..providers.embeddings import Embedder
from ..providers.llm import LLM
from ..tools.base import Tool, ToolResult
from .cache import MISS, Cache
from .cost import UsageMeter, estimate_tokens


def _hash(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


# --- metering ---------------------------------------------------------------
class MeteredEmbedder(Embedder):
    def __init__(self, inner: Embedder, meter: UsageMeter, model: str) -> None:
        self._inner = inner
        self._meter = meter
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._meter.record(
            "embedding", self._model, sum(estimate_tokens(t) for t in texts)
        )
        return self._inner.embed(texts)


class MeteredLLM(LLM):
    def __init__(self, inner: LLM, meter: UsageMeter, model: str) -> None:
        self._inner = inner
        self._meter = meter
        self._model = model

    def generate(self, system: str, user: str) -> str:
        out = self._inner.generate(system, user)
        self._meter.record(
            "llm", self._model,
            input_tokens=estimate_tokens(system) + estimate_tokens(user),
            output_tokens=estimate_tokens(out),
        )
        return out


# --- caching ----------------------------------------------------------------
class CachingEmbedder(Embedder):
    def __init__(self, inner: Embedder, cache: Cache) -> None:
        self._inner = inner
        self._cache = cache

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        missing_texts: list[str] = []
        missing_idx: list[int] = []
        for i, t in enumerate(texts):
            cached = self._cache.get(_hash("emb", t))
            if cached is MISS:
                missing_texts.append(t)
                missing_idx.append(i)
            else:
                out[i] = cached
        if missing_texts:
            vectors = self._inner.embed(missing_texts)  # only misses hit the real call
            for i, t, v in zip(missing_idx, missing_texts, vectors):
                self._cache.set(_hash("emb", t), v)
                out[i] = v
        return [v for v in out if v is not None]


class CachingLLM(LLM):
    def __init__(self, inner: LLM, cache: Cache) -> None:
        self._inner = inner
        self._cache = cache

    def generate(self, system: str, user: str) -> str:
        key = _hash("llm", system, user)
        cached = self._cache.get(key)
        if cached is not MISS:
            return cached
        out = self._inner.generate(system, user)
        self._cache.set(key, out)
        return out


class CachingTool(Tool):
    """Caches a tool's successful results by (tool, ticker) with a TTL.
    News/market are time-sensitive, so the TTL keeps them fresh; failures are
    never cached (so a transient outage doesn't get stuck)."""

    def __init__(self, inner: Tool, cache: Cache, ttl_seconds: float, clock=time.time) -> None:
        self._inner = inner
        self.name = inner.name
        self._cache = cache
        self._ttl = ttl_seconds
        self._clock = clock

    def _fetch(self, ticker: str) -> ToolResult:  # satisfies ABC; not used directly
        return self._inner.fetch(ticker)

    def fetch(self, ticker: str) -> ToolResult:
        key = _hash("tool", self._inner.name, ticker.upper())
        now = self._clock()
        entry = self._cache.get(key)
        if entry is not MISS:
            ts, result = entry
            if now - ts < self._ttl:
                return result
        result = self._inner.fetch(ticker)
        if result.ok:  # cache successes only
            self._cache.set(key, (now, result))
        return result
