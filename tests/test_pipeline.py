"""End-to-end tests for the Phase 0 pipeline (fake providers, fully offline).

Run with pytest:      pytest -q
Or directly:          python -m tests.test_pipeline
"""
from __future__ import annotations

import re

from app.config import Settings
from app.pipeline import ResearchPipeline
from app.report import SECTIONS


def _pipeline() -> ResearchPipeline:
    # Force fake mode explicitly so the test never depends on env.
    return ResearchPipeline(Settings(provider_mode="fake", data_dir="data"))


def test_ingest_produces_chunks() -> None:
    p = _pipeline()
    n = p.ingest("AAPL")
    assert n > 0, "expected at least one chunk from the sample document"


def test_research_returns_all_sections() -> None:
    p = _pipeline()
    report = p.research("What are the key risks and opportunities for AAPL?")
    for section in SECTIONS:
        assert f"## {section}" in report.markdown, f"missing section: {section}"


def test_retrieval_is_relevant_for_risk_query() -> None:
    p = _pipeline()
    p.ingest("AAPL")
    report = p.research("What regulatory and supply chain risks does AAPL face?")
    top_sources = [rc.chunk.source for rc in report.retrieved]
    # The "Key Risks" section of the source doc should surface in the top-k.
    assert any("Risk" in s for s in top_sources), (
        f"expected a Risks source in top-k, got: {top_sources}"
    )


def test_every_citation_maps_to_a_retrieved_source() -> None:
    """Faithfulness-lite: no citation may reference a source that wasn't
    actually retrieved. This is the seed of the Phase 1 faithfulness eval."""
    p = _pipeline()
    report = p.research("Give me a full research note on AAPL")
    n_sources = len(report.retrieved)
    cited = {int(x) for x in re.findall(r"\[S(\d+)\]", report.markdown)}
    for c in cited:
        assert 1 <= c <= n_sources, (
            f"citation [S{c}] is out of range (only {n_sources} sources retrieved)"
        )
    assert cited, "expected the report to contain at least one citation"


def test_ticker_extraction_from_question() -> None:
    p = _pipeline()
    report = p.research("What is the outlook for $AAPL this year?")
    assert report.ticker == "AAPL"


# --- manual runner so this works without pytest installed --------------------
if __name__ == "__main__":
    tests = [
        ("test_ingest_produces_chunks", test_ingest_produces_chunks),
        ("test_research_returns_all_sections", test_research_returns_all_sections),
        ("test_retrieval_is_relevant_for_risk_query", test_retrieval_is_relevant_for_risk_query),
        ("test_every_citation_maps_to_a_retrieved_source", test_every_citation_maps_to_a_retrieved_source),
        ("test_ticker_extraction_from_question", test_ticker_extraction_from_question),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
