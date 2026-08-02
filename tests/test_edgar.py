"""Offline tests for the SEC EDGAR filings tool's PARSING logic.

The network calls can't run in CI without hitting SEC, but the parsing is pure
and fully testable with fixtures. These fixtures mirror the real JSON/HTML shapes.

Run:  python -m tests.test_edgar   (or via pytest)
"""
from __future__ import annotations

from app.tools.real import (
    build_document_url,
    find_latest_form,
    html_to_text,
    parse_cik_from_tickers,
)

COMPANY_TICKERS = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["8-K", "10-K", "10-Q"],
            "accessionNumber": [
                "0000320193-24-000010",
                "0000320193-23-000106",
                "0000320193-23-000077",
            ],
            "primaryDocument": ["a8k.htm", "aapl-20230930.htm", "a10q.htm"],
            "filingDate": ["2024-01-15", "2023-11-03", "2023-08-04"],
        }
    }
}


def test_parse_cik_zero_padded() -> None:
    assert parse_cik_from_tickers(COMPANY_TICKERS, "AAPL") == "0000320193"
    assert parse_cik_from_tickers(COMPANY_TICKERS, "msft") == "0000789019"
    assert parse_cik_from_tickers(COMPANY_TICKERS, "ZZZZ") is None


def test_find_latest_10k() -> None:
    latest = find_latest_form(SUBMISSIONS, "10-K")
    assert latest is not None
    assert latest["accession"] == "0000320193-23-000106"
    assert latest["primary_document"] == "aapl-20230930.htm"
    assert latest["filing_date"] == "2023-11-03"


def test_find_missing_form_returns_none() -> None:
    assert find_latest_form(SUBMISSIONS, "S-1") is None


def test_build_document_url() -> None:
    url = build_document_url("0000320193", "0000320193-23-000106", "aapl-20230930.htm")
    assert url == (
        "https://www.sec.gov/Archives/edgar/data/"
        "320193/000032019323000106/aapl-20230930.htm"
    )


def test_html_to_text_strips_tags_scripts_and_entities() -> None:
    raw = (
        "<html><body><h1>Risk Factors</h1>"
        "<p>Revenue &amp; margins may decline.</p>"
        "<script>evil()</script><style>.x{}</style>"
        "</body></html>"
    )
    text = html_to_text(raw)
    assert "Risk Factors" in text
    assert "Revenue & margins may decline." in text
    assert "evil" not in text and "{}" not in text


if __name__ == "__main__":
    tests = [
        ("test_parse_cik_zero_padded", test_parse_cik_zero_padded),
        ("test_find_latest_10k", test_find_latest_10k),
        ("test_find_missing_form_returns_none", test_find_missing_form_returns_none),
        ("test_build_document_url", test_build_document_url),
        ("test_html_to_text_strips_tags_scripts_and_entities", test_html_to_text_strips_tags_scripts_and_entities),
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
