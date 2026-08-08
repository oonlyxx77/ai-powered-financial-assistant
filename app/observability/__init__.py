"""Observability package: cost, latency, caching + composition helpers."""
from __future__ import annotations

from ..providers.embeddings import Embedder
from ..providers.llm import LLM
from ..tools.base import Tool
from .cache import Cache, InMemoryCache
from .cost import PRICES, UsageMeter, estimate_tokens
from .latency import LatencyTracker, MetricsRegistry
from .wrappers import (
    CachingEmbedder,
    CachingLLM,
    CachingTool,
    MeteredEmbedder,
    MeteredLLM,
)

__all__ = [
    "UsageMeter",
    "MetricsRegistry",
    "LatencyTracker",
    "Cache",
    "InMemoryCache",
    "PRICES",
    "estimate_tokens",
    "instrument_embedder",
    "instrument_llm",
    "instrument_tools",
]


def instrument_embedder(inner: Embedder, meter: UsageMeter, cache: Cache, model: str) -> Embedder:
    """caching( metered( inner ) ) — cache hits record no usage."""
    return CachingEmbedder(MeteredEmbedder(inner, meter, model), cache)


def instrument_llm(inner: LLM, meter: UsageMeter, cache: Cache, model: str) -> LLM:
    return CachingLLM(MeteredLLM(inner, meter, model), cache)


def instrument_tools(tools: list[Tool], cache: Cache, ttl_seconds: float) -> list[Tool]:
    return [CachingTool(t, cache, ttl_seconds) for t in tools]
