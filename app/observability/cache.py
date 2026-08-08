"""Caching.

A tiny Cache interface + an in-memory LRU implementation with hit/miss counters.
Used to cache embeddings, LLM completions, and tool results so repeated tickers
don't re-fetch and re-embed (embedding a 60k-char 10-K repeatedly is the
expensive case this targets).

A MISS sentinel distinguishes "key absent" from "stored value is None".
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Any

MISS = object()  # sentinel: returned by get() when the key is absent


class Cache(ABC):
    @abstractmethod
    def get(self, key: str) -> Any:  # returns value or MISS
        raise NotImplementedError

    @abstractmethod
    def set(self, key: str, value: Any) -> None:
        raise NotImplementedError


class InMemoryCache(Cache):
    def __init__(self, maxsize: int = 2048) -> None:
        self._store: "OrderedDict[str, Any]" = OrderedDict()
        self._maxsize = maxsize
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any:
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return self._store[key]
        self.misses += 1
        return MISS

    def set(self, key: str, value: Any) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self._maxsize:
            self._store.popitem(last=False)  # evict least-recently-used

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._store)}

    def __len__(self) -> int:
        return len(self._store)
