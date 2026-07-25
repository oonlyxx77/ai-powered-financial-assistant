"""Provider factory.

The ONE place that branches on PROVIDER_MODE. Everything else depends only on
the Embedder / VectorStore / LLM interfaces, so adding a new backend (e.g.
pgvector, a different LLM) means adding a branch here and nothing else.
"""
from __future__ import annotations

from ..config import Settings
from .embeddings import Embedder, FakeEmbedder, LocalEmbedder, OpenAIEmbedder
from .llm import LLM, FakeLLM, OpenAILLM
from .vectorstore import InMemoryVectorStore, VectorStore


def make_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai but OPENAI_API_KEY is not set")
        return OpenAIEmbedder(settings.openai_api_key, settings.embedding_model)
    if provider == "local":
        return LocalEmbedder(settings.local_embedding_model)
    return FakeEmbedder(dim=settings.fake_embed_dim)


def make_vector_store(settings: Settings) -> VectorStore:
    # Phase 0 always in-memory. Phase 1 adds: if mode == "pgvector": PgVectorStore(...)
    return InMemoryVectorStore()


def make_llm(settings: Settings) -> LLM:
    if settings.provider_mode == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("PROVIDER_MODE=openai but OPENAI_API_KEY is not set")
        return OpenAILLM(settings.openai_api_key, settings.llm_model)
    return FakeLLM()
