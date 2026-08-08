"""API-boundary schemas (pydantic). Only imported by main.py.

The pipeline itself uses plain dataclasses (app/types.py), so the core stays
testable without pydantic/FastAPI installed. This module just adapts between
the HTTP layer and the domain types.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    question: str = Field(
        ...,
        description="A question or a ticker, e.g. 'What are the risks for $AAPL?' or 'AAPL'.",
        examples=["What are the key risks and opportunities for AAPL?"],
    )
    ticker: str | None = Field(
        default=None,
        description="Optional explicit ticker. If omitted, it is extracted from the question.",
        examples=["AAPL"],
    )


class SourceRef(BaseModel):
    tag: str
    source: str
    score: float


class ResearchResponse(BaseModel):
    ticker: str
    question: str
    report_markdown: str
    sources: list[str]
    retrieved: list[SourceRef]
    unavailable_sources: list[str] = []
    faithfulness: float | None = None
    cost_usd: float | None = None
    tokens: int | None = None
    latency_ms: dict = {}
