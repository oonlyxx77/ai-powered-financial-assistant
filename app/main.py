"""FastAPI application (Phase 2: planner-backed).

Run locally:
    uvicorn app.main:app --reload
Then open http://localhost:8000/docs and try POST /research.

Works with PROVIDER_MODE=fake out of the box (no API key). Set PROVIDER_MODE=openai
plus OPENAI_API_KEY to use real models, and TOOLS_PROVIDER=real for real tools.
"""
from __future__ import annotations

import os
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .ingestion import load_uploaded_document
from .planner import ResearchPlanner
from .observability.tracing import tracing_status as _tracing_status
from .schemas import ResearchRequest, ResearchResponse, SourceRef

app = FastAPI(title="Financial Research Assistant")

# CORS origins from config: "*" for local dev, or your real UI origin in prod.
from .config import get_settings as _get_settings
_origins = [o.strip() for o in _get_settings().cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# One planner instance for the process. It gathers context per request via tools.
planner = ResearchPlanner()

# Phase 3: distributed tracing (optional). No-op unless TRACING_ENABLED=true and
# the opentelemetry packages are installed. Guarded so it can never break startup.
try:
    from .observability.tracing import setup_tracing

    if setup_tracing(planner.settings):
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor().instrument_app(app)
except Exception:  # noqa: BLE001
    pass


@app.get("/health")
def health() -> dict:
    # report each tool's ACTUAL provider (Real* vs Fake*), since per-tool
    # overrides mean the top-level TOOLS_PROVIDER can be misleading.
    tools = {
        t.name: ("real" if type(t).__name__.startswith("Real") else "fake")
        for t in planner.tools
    }
    return {
        "status": "ok",
        "provider_mode": planner.settings.provider_mode,
        "embedding_provider": planner.settings.embedding_provider,
        "tools": tools,
        "tracing": _tracing_status(),
    }


@app.get("/metrics")
def metrics() -> dict:
    """p50/p95 latency per stage + cache stats (accumulated across requests)."""
    return {
        "latency": planner.metrics.snapshot(),
        "cache": {
            "embeddings": planner._embed_cache.stats(),
            "llm": planner._llm_cache.stats(),
            "tools": planner._tool_cache.stats(),
        },
    }


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest) -> ResearchResponse:
    try:
        report = planner.research(req.question, ticker=req.ticker)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return ResearchResponse(
        ticker=report.ticker,
        question=report.question,
        report_markdown=report.markdown,
        sources=report.sources,
        retrieved=[
            SourceRef(tag=f"S{i}", source=rc.chunk.source, score=round(rc.score, 4))
            for i, rc in enumerate(report.retrieved, start=1)
        ],
        unavailable_sources=report.unavailable_sources,
        faithfulness=report.faithfulness,
        cost_usd=report.cost_usd,
        tokens=report.tokens,
        latency_ms=report.latency_ms,
    )


@app.post("/research/upload", response_model=ResearchResponse)
async def research_with_upload(
    ticker: str = Form(...),
    question: str = Form("Provide a research overview."),
    file: UploadFile = File(...),
) -> ResearchResponse:
    """Research a ticker using an uploaded document (.pdf/.md/.txt) as an extra
    source, alongside the tool-gathered context. Requires python-multipart."""
    suffix = os.path.splitext(file.filename or "")[1] or ".txt"
    with tempfile.NamedTemporaryFile("wb", suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        extra = load_uploaded_document(path, ticker)
        report = planner.research(question, ticker=ticker, extra_documents=extra)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        os.unlink(path)

    return ResearchResponse(
        ticker=report.ticker,
        question=report.question,
        report_markdown=report.markdown,
        sources=report.sources,
        retrieved=[
            SourceRef(tag=f"S{i}", source=rc.chunk.source, score=round(rc.score, 4))
            for i, rc in enumerate(report.retrieved, start=1)
        ],
        unavailable_sources=report.unavailable_sources,
        faithfulness=report.faithfulness,
        cost_usd=report.cost_usd,
        tokens=report.tokens,
        latency_ms=report.latency_ms,
    )
