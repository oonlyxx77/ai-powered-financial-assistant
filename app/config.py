"""Central configuration.

Deliberately uses plain os.getenv + a dataclass (not pydantic-settings) so the
core pipeline has ZERO heavy dependencies and can run/test fully offline.

The one setting that matters most in Phase 0 is PROVIDER_MODE:
  - "fake"   -> deterministic offline embedder/LLM. No API keys, no network.
  - "openai" -> real embedding model + real LLM (you supply OPENAI_API_KEY).

Everything else in the codebase is written against interfaces, so flipping this
one value is the ONLY change needed to go from offline demo to real models.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    provider_mode: str = os.getenv("PROVIDER_MODE", "fake")  # "fake" | "openai"

    # Chunking
    chunk_size_chars: int = int(os.getenv("CHUNK_SIZE_CHARS", "800"))
    chunk_overlap_chars: int = int(os.getenv("CHUNK_OVERLAP_CHARS", "120"))

    # Retrieval
    top_k: int = int(os.getenv("TOP_K", "5"))

    # Phase 1: retrieval strategy + knobs
    # "dense" | "keyword" | "hybrid" | "hybrid_rerank"
    retrieval_strategy: str = os.getenv("RETRIEVAL_STRATEGY", "hybrid")
    fetch_k: int = int(os.getenv("FETCH_K", "20"))   # candidates before rerank/fuse
    rrf_k: int = int(os.getenv("RRF_K", "60"))       # reciprocal-rank-fusion constant

    # Fake embedder dimensionality (only used in fake mode)
    fake_embed_dim: int = int(os.getenv("FAKE_EMBED_DIM", "256"))

    # Embedder choice is INDEPENDENT of the LLM choice. You can run real local
    # embeddings while keeping the fake LLM (perfect for the retrieval eval).
    # "fake" | "openai" | "local"; defaults to provider_mode for back-compat.
    embedding_provider: str = os.getenv(
        "EMBEDDING_PROVIDER", os.getenv("PROVIDER_MODE", "fake")
    )
    local_embedding_model: str = os.getenv("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Real provider settings (only read in openai mode)
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # Phase 2: external tools. "fake" | "real".
    # TOOLS_PROVIDER is the default; each tool can be overridden independently so
    # you can run real filings (free, via SEC EDGAR) with fake news/market.
    tools_provider: str = os.getenv("TOOLS_PROVIDER", "fake")
    filings_provider: str = os.getenv("FILINGS_PROVIDER", os.getenv("TOOLS_PROVIDER", "fake"))
    news_provider: str = os.getenv("NEWS_PROVIDER", os.getenv("TOOLS_PROVIDER", "fake"))
    market_provider: str = os.getenv("MARKET_PROVIDER", os.getenv("TOOLS_PROVIDER", "fake"))
    news_api_key: str = os.getenv("NEWS_API_KEY", "")
    market_api_key: str = os.getenv("MARKET_API_KEY", "")
    # Finnhub: one key powers BOTH the real news and market tools.
    finnhub_api_key: str = os.getenv("FINNHUB_API_KEY", "")
    news_lookback_days: int = int(os.getenv("NEWS_LOOKBACK_DAYS", "14"))
    news_limit: int = int(os.getenv("NEWS_LIMIT", "6"))

    # SEC EDGAR (real filings tool). SEC asks for a User-Agent identifying you;
    # set it to "Your Name your@email.com". Large filings are capped for demo use.
    sec_user_agent: str = os.getenv("SEC_USER_AGENT", "Financial Research Assistant example@example.com")
    edgar_max_chars: int = int(os.getenv("EDGAR_MAX_CHARS", "60000"))

    # Where Phase 0 sample documents live
    data_dir: str = os.getenv("DATA_DIR", "data")

    # Phase 3: streaming ingestion. "fake" (in-memory bus) | "kafka".
    stream_provider: str = os.getenv("STREAM_PROVIDER", "fake")
    kafka_bootstrap_servers: str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    news_topic: str = os.getenv("NEWS_TOPIC", "news.raw")
    stream_tickers: str = os.getenv("STREAM_TICKERS", "AAPL,MSFT,NVDA,JPM")
    live_news_k: int = int(os.getenv("LIVE_NEWS_K", "3"))

    # Phase 3: observability (cost / latency / caching)
    observability_enabled: bool = os.getenv("OBSERVABILITY_ENABLED", "true").lower() == "true"
    cache_maxsize: int = int(os.getenv("CACHE_MAXSIZE", "2048"))
    tool_cache_ttl_seconds: float = float(os.getenv("TOOL_CACHE_TTL_SECONDS", "300"))

    # Phase 3: distributed tracing (OpenTelemetry). Off by default — zero cost
    # and no dependency until you turn it on.
    tracing_enabled: bool = os.getenv("TRACING_ENABLED", "false").lower() == "true"
    otel_service_name: str = os.getenv("OTEL_SERVICE_NAME", "financial-research-assistant")
    otel_exporter: str = os.getenv("OTEL_EXPORTER", "otlp")  # "otlp" | "console"
    otel_endpoint: str = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")

    # Deployment: comma-separated allowed CORS origins. "*" is fine for local dev;
    # set to your real UI origin (e.g. https://app.example.com) in production.
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")


def get_settings() -> Settings:
    return Settings()
