"""Tests for the Phase 2 planner.

Covers the behaviors that define an agentic assistant (vs a plain pipeline):
  - a full report is produced from tool-gathered context
  - structured market data is injected as a citable source
  - a dead tool degrades the report instead of crashing it
  - the faithfulness gate runs and attaches a score

Run:  python -m tests.test_planner   (or via pytest)
"""
from __future__ import annotations

from app.config import Settings
from app.planner import ResearchPlanner
from app.report import SECTIONS
from app.tools.fake import FakeFilingsTool, FakeMarketTool, FakeNewsTool


def _planner(**tool_overrides) -> ResearchPlanner:
    p = ResearchPlanner(Settings(provider_mode="fake", data_dir="data"))
    if tool_overrides:
        p.tools = tool_overrides["tools"]
    return p


def test_research_produces_full_report() -> None:
    p = _planner()
    report = p.research("What are the risks and opportunities for AAPL?")
    for section in SECTIONS:
        assert f"## {section}" in report.markdown, f"missing section: {section}"
    assert report.ticker == "AAPL"


def test_bare_ticker_uses_broad_query() -> None:
    p = _planner()
    report = p.research("AAPL")
    assert report.ticker == "AAPL"
    assert len(report.retrieved) > 0


def test_market_data_is_injected_as_source() -> None:
    p = _planner()
    report = p.research("AAPL")
    assert report.market_included is True
    assert any(rc.chunk.source.endswith("Market Data") for rc in report.retrieved)


def test_faithfulness_gate_runs() -> None:
    p = _planner()
    report = p.research("AAPL")
    assert report.faithfulness is not None
    assert report.faithfulness >= 0.7  # fake LLM copies from sources -> faithful
    assert "faithfulness" in report.markdown  # quality footer present


def test_graceful_degradation_when_news_down() -> None:
    tools = [FakeFilingsTool("data"), FakeNewsTool(fail=True), FakeMarketTool()]
    p = _planner(tools=tools)
    report = p.research("AAPL")
    # report still produced, market still present, news flagged unavailable
    assert "news" in report.unavailable_sources
    assert report.market_included is True
    assert "## Recent News Context" in report.markdown
    assert "unavailable sources: news" in report.markdown


def test_survives_all_text_tools_down() -> None:
    # Even with no text at all, market-only report should not crash.
    tools = [FakeFilingsTool("data", fail=True), FakeNewsTool(fail=True), FakeMarketTool()]
    p = _planner(tools=tools)
    report = p.research("AAPL")
    assert report.market_included is True
    assert "filings" in report.unavailable_sources
    assert "news" in report.unavailable_sources


if __name__ == "__main__":
    tests = [
        ("test_research_produces_full_report", test_research_produces_full_report),
        ("test_bare_ticker_uses_broad_query", test_bare_ticker_uses_broad_query),
        ("test_market_data_is_injected_as_source", test_market_data_is_injected_as_source),
        ("test_faithfulness_gate_runs", test_faithfulness_gate_runs),
        ("test_graceful_degradation_when_news_down", test_graceful_degradation_when_news_down),
        ("test_survives_all_text_tools_down", test_survives_all_text_tools_down),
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
