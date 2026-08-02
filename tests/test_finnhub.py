"""Offline tests for the Finnhub tools' PARSING logic.

The HTTP calls need a live key, but parsing is pure and testable with fixtures
shaped like Finnhub's real responses (/company-news, /quote, /stock/metric).

Run:  python -m tests.test_finnhub   (or via pytest)
"""
from __future__ import annotations

from app.tools.real import format_market_cap, parse_market, parse_news

# /company-news returns a list of article objects
NEWS_RESPONSE = [
    {
        "headline": "Apple unveils new AI features",
        "summary": "The company announced on-device AI across its lineup.",
        "source": "Reuters",
        "datetime": 1719000000,
        "url": "https://example.com/1",
    },
    {
        "headline": "Apple faces EU scrutiny",
        "summary": "",
        "source": "Bloomberg",
        "datetime": 1719000500,
        "url": "https://example.com/2",
    },
]

# /quote
QUOTE_RESPONSE = {"c": 225.5, "d": 1.2, "dp": 0.53, "h": 227.0, "l": 223.0, "o": 224.0, "pc": 224.3}

# /stock/metric?metric=all
METRIC_RESPONSE = {
    "metric": {
        "peTTM": 34.12,
        "marketCapitalization": 3_400_000,  # millions -> 3.4T
        "52WeekHigh": 237.23,
        "52WeekLow": 164.08,
    },
    "symbol": "AAPL",
}


def test_parse_news_builds_documents() -> None:
    docs = parse_news(NEWS_RESPONSE, "AAPL", limit=6)
    assert len(docs) == 2
    assert docs[0].ticker == "AAPL"
    assert "AI features" in docs[0].text
    assert "Reuters" in docs[0].source
    # article with no summary still yields a headline-only doc
    assert "EU scrutiny" in docs[1].text


def test_parse_news_respects_limit() -> None:
    docs = parse_news(NEWS_RESPONSE, "AAPL", limit=1)
    assert len(docs) == 1


def test_parse_news_empty() -> None:
    assert parse_news([], "AAPL", limit=6) == []


def test_format_market_cap() -> None:
    assert format_market_cap(3_400_000) == "3.40T"
    assert format_market_cap(580_000) == "580.00B"
    assert format_market_cap(250) == "250M"
    assert format_market_cap(None) is None
    assert format_market_cap(0) is None


def test_parse_market_snapshot() -> None:
    snap = parse_market("AAPL", QUOTE_RESPONSE, METRIC_RESPONSE)
    assert snap.ticker == "AAPL"
    assert snap.price == 225.5
    assert snap.pe_ratio == 34.12
    assert snap.market_cap == "3.40T"
    assert snap.week52_range == "164.08 - 237.23"
    assert "AAPL" in snap.to_prompt_text()


def test_parse_market_handles_missing_fields() -> None:
    # empty responses shouldn't crash; fields just become None
    snap = parse_market("AAPL", {}, {})
    assert snap.price is None
    assert snap.pe_ratio is None
    assert snap.market_cap is None
    assert snap.week52_range is None


def test_parse_market_pe_fallback() -> None:
    metric = {"metric": {"peBasicExclExtraTTM": 20.0, "marketCapitalization": 1_000}}
    snap = parse_market("XYZ", {"c": 10}, metric)
    assert snap.pe_ratio == 20.0  # fell back from peTTM to peBasicExclExtraTTM
    assert snap.market_cap == "1.00B"


if __name__ == "__main__":
    tests = [
        ("test_parse_news_builds_documents", test_parse_news_builds_documents),
        ("test_parse_news_respects_limit", test_parse_news_respects_limit),
        ("test_parse_news_empty", test_parse_news_empty),
        ("test_format_market_cap", test_format_market_cap),
        ("test_parse_market_snapshot", test_parse_market_snapshot),
        ("test_parse_market_handles_missing_fields", test_parse_market_handles_missing_fields),
        ("test_parse_market_pe_fallback", test_parse_market_pe_fallback),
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
