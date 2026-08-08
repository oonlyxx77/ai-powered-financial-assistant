"""Plain domain types shared across the pipeline.

Kept as dataclasses (not pydantic) so every layer below the API can be imported
and unit-tested without FastAPI/pydantic installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    """A raw source document before chunking (a filing, a news article, etc.)."""
    text: str
    source: str          # human-readable source name, e.g. "AAPL 10-K (Business)"
    ticker: str


@dataclass
class Chunk:
    """A chunk of a document, the unit we embed and retrieve."""
    id: str
    text: str
    source: str
    ticker: str
    embedding: Optional[list[float]] = None


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class Report:
    ticker: str
    question: str
    markdown: str
    sources: list[str] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)  # for eval/debug
    # Phase 2 planner metadata
    unavailable_sources: list[str] = field(default_factory=list)
    market_included: bool = False
    faithfulness: Optional[float] = None
    citation_coverage: Optional[float] = None
    # Phase 3 observability
    cost_usd: Optional[float] = None
    tokens: Optional[int] = None
    latency_ms: dict = field(default_factory=dict)
