"""Tests for the Phase 2 tool layer.

The two that matter most:
  - test_fetch_never_raises: a broken tool returns a failure result, not an
    exception. This is what lets the report degrade instead of crashing.
  - test_gather_context_*: text (news/filings) and structured data (market) are
    separated correctly, and a failing tool is recorded while the rest proceed.

Run:  python -m tests.test_tools   (or via pytest)
"""
from __future__ import annotations

from app.tools import gather_context, make_tools
from app.tools.base import Tool, ToolResult
from app.tools.fake import FakeFilingsTool, FakeMarketTool, FakeNewsTool

DATA_DIR = "data"


def test_fake_filings_returns_documents() -> None:
    res = FakeFilingsTool(DATA_DIR).fetch("AAPL")
    assert res.ok and len(res.documents) > 0
    assert res.market is None


def test_fake_news_returns_text_documents() -> None:
    res = FakeNewsTool().fetch("AAPL")
    assert res.ok and len(res.documents) >= 1
    assert all(d.ticker == "AAPL" for d in res.documents)


def test_fake_market_returns_structured_snapshot() -> None:
    res = FakeMarketTool().fetch("AAPL")
    assert res.ok and res.market is not None
    assert res.market.ticker == "AAPL"
    assert not res.documents  # market is data, not text
    assert "AAPL" in res.market.to_prompt_text()


def test_fetch_never_raises() -> None:
    # A tool that blows up must yield a failure result, not propagate.
    res = FakeNewsTool(fail=True).fetch("AAPL")
    assert res.ok is False
    assert res.error and "outage" in res.error


def test_gather_context_separates_text_and_data() -> None:
    tools = make_tools_fake()
    bundle = gather_context("AAPL", tools)
    assert len(bundle.documents) > 0          # filings + news text
    assert bundle.market is not None          # market data
    assert "news" in bundle.sources_used
    assert "filings" in bundle.sources_used
    assert "market" in bundle.sources_used
    assert bundle.failures == []


def test_gather_context_degrades_gracefully() -> None:
    # News tool is down; filings + market must still populate, failure recorded.
    tools = [
        FakeFilingsTool(DATA_DIR),
        FakeNewsTool(fail=True),
        FakeMarketTool(),
    ]
    bundle = gather_context("AAPL", tools)
    assert bundle.market is not None                 # market survived
    assert any(d.source.endswith("Key Risks") or "—" in d.source
               for d in bundle.documents)            # filings survived
    assert "news" not in bundle.sources_used
    assert len(bundle.failures) == 1
    assert "news" in bundle.failures[0]


def test_make_tools_default_is_fake() -> None:
    from app.config import Settings

    tools = make_tools(Settings(data_dir=DATA_DIR))
    names = {t.name for t in tools}
    assert names == {"filings", "news", "market"}


def make_tools_fake() -> list[Tool]:
    return [FakeFilingsTool(DATA_DIR), FakeNewsTool(), FakeMarketTool()]


if __name__ == "__main__":
    tests = [
        ("test_fake_filings_returns_documents", test_fake_filings_returns_documents),
        ("test_fake_news_returns_text_documents", test_fake_news_returns_text_documents),
        ("test_fake_market_returns_structured_snapshot", test_fake_market_returns_structured_snapshot),
        ("test_fetch_never_raises", test_fetch_never_raises),
        ("test_gather_context_separates_text_and_data", test_gather_context_separates_text_and_data),
        ("test_gather_context_degrades_gracefully", test_gather_context_degrades_gracefully),
        ("test_make_tools_default_is_fake", test_make_tools_default_is_fake),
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
