"""FastAPI application.

Run locally:
    uvicorn app.main:app --reload
Then open http://localhost:8000/docs and try POST /research.

Works with PROVIDER_MODE=fake out of the box (no API key). Set PROVIDER_MODE=openai
plus OPENAI_API_KEY to use real models.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from .pipeline import ResearchPipeline
from .schemas import ResearchRequest, ResearchResponse, SourceRef

app = FastAPI(title="Financial Research Assistant — Phase 0")

# One pipeline instance for the process. In-memory store persists across
# requests for the app's lifetime (fine for Phase 0).
pipeline = ResearchPipeline()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "provider_mode": pipeline.settings.provider_mode}


@app.post("/ingest")
def ingest(ticker: str) -> dict[str, object]:
    try:
        n = pipeline.ingest(ticker)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return {"ticker": ticker.upper(), "chunks_ingested": n}


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest) -> ResearchResponse:
    try:
        report = pipeline.research(req.question, ticker=req.ticker)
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
    )
