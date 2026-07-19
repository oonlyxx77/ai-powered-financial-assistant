"""Embedding providers.

An embedder turns text into a fixed-length vector so we can measure semantic
(here: lexical) similarity between a query and document chunks.

- Embedder:        the interface everything else depends on.
- FakeEmbedder:    offline, deterministic, no network. Uses a "hashing
                   vectorizer" — each token is hashed into one of D buckets and
                   we count occurrences, then L2-normalize. This gives REAL
                   lexical similarity (a query about "revenue" scores highest
                   against chunks that mention revenue), which is enough to prove
                   the whole retrieval loop end-to-end with zero dependencies.
- OpenAIEmbedder:  the real thing. You implement one method; nothing else in the
                   codebase changes.
"""
from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per input text."""
        raise NotImplementedError


class FakeEmbedder(Embedder):
    """Deterministic, dependency-free embedder for offline dev + tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> int:
        h = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(h, 16) % self.dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for tok in _tokenize(text):
                vec[self._bucket(tok)] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            vectors.append(vec.tolist())
        return vectors


class OpenAIEmbedder(Embedder):
    """Real embedding provider.

    NOTE: the OpenAI SDK and model names move fast. Before relying on this,
    verify the current SDK import + model name in the official docs. The shape
    below matches the openai>=1.x client at the time of writing.
    """

    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI  # imported lazily so fake mode needs no install

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]
