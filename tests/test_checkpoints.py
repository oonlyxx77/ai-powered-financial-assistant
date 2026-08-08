"""Tests for the two Phase 2 sub-checkpoints: ticker resolution + upload ingestion.

Run:  python -m tests.test_checkpoints   (or via pytest)
"""
from __future__ import annotations

import os
import tempfile

from app.config import Settings
from app.ingestion import load_uploaded_document
from app.planner import ResearchPlanner
from app.ticker import TickerResolver


# --- ticker resolution ------------------------------------------------------
def test_resolves_explicit_dollar_ticker() -> None:
    assert TickerResolver().resolve("outlook for $NVDA this year?") == "NVDA"


def test_resolves_company_name() -> None:
    r = TickerResolver()
    assert r.resolve("What are the risks for Apple?") == "AAPL"
    assert r.resolve("How is Microsoft doing?") == "MSFT"
    assert r.resolve("research JPMorgan Chase") == "JPM"


def test_resolves_bare_symbol() -> None:
    assert TickerResolver().resolve("AAPL") == "AAPL"


def test_returns_none_when_unresolvable() -> None:
    assert TickerResolver().resolve("tell me about the weather") is None


def test_resolves_typo_company_name() -> None:
    r = TickerResolver()
    assert r.resolve("opportunity for Nvdia 2026") == "NVDA"   # transposed letters
    assert r.resolve("how is Mircosoft doing") == "MSFT"       # transposed letters


def test_fuzzy_does_not_match_ordinary_words() -> None:
    # ordinary words must not be mistaken for a company
    assert TickerResolver().resolve("what is the opportunity in 2026") is None


def test_dollar_ticker_beats_name() -> None:
    # explicit symbol should win over a name mention
    assert TickerResolver().resolve("compare $MSFT to Apple") == "MSFT"


# --- upload ingestion -------------------------------------------------------
def test_ingest_markdown_upload() -> None:
    content = "# Title\n## Overview\nThe company builds widgets.\n## Risks\nSupply issues.\n"
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(content)
        path = f.name
    try:
        docs = load_uploaded_document(path, "TEST")
        assert len(docs) == 2  # Overview + Risks
        assert all(d.ticker == "TEST" for d in docs)
    finally:
        os.unlink(path)


def test_ingest_txt_upload() -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("Some uploaded research notes about the company.")
        path = f.name
    try:
        docs = load_uploaded_document(path, "TEST")
        assert len(docs) == 1
        assert "Upload" in docs[0].source
    finally:
        os.unlink(path)


def test_unsupported_upload_type_raises() -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".xyz", delete=False) as f:
        path = f.name
    try:
        raised = False
        try:
            load_uploaded_document(path, "TEST")
        except ValueError:
            raised = True
        assert raised
    finally:
        os.unlink(path)


# --- planner integrates an upload ------------------------------------------
def test_planner_uses_uploaded_document() -> None:
    content = "## Special Risk\nA highly unusual proprietary risk factor xyzzy.\n"
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(content)
        path = f.name
    try:
        docs = load_uploaded_document(path, "AAPL")
        p = ResearchPlanner(Settings(provider_mode="fake", data_dir="data"))
        # query for the upload's UNIQUE term to prove the uploaded doc is in the
        # searchable corpus (not just that generic 'risk' chunks exist)
        report = p.research("What is the xyzzy risk factor for AAPL?", extra_documents=docs)
        assert any("xyzzy" in rc.chunk.text for rc in report.retrieved), \
            "uploaded document was not retrievable in the corpus"
    finally:
        os.unlink(path)


if __name__ == "__main__":
    tests = [
        ("test_resolves_explicit_dollar_ticker", test_resolves_explicit_dollar_ticker),
        ("test_resolves_company_name", test_resolves_company_name),
        ("test_resolves_bare_symbol", test_resolves_bare_symbol),
        ("test_returns_none_when_unresolvable", test_returns_none_when_unresolvable),
        ("test_resolves_typo_company_name", test_resolves_typo_company_name),
        ("test_fuzzy_does_not_match_ordinary_words", test_fuzzy_does_not_match_ordinary_words),
        ("test_dollar_ticker_beats_name", test_dollar_ticker_beats_name),
        ("test_ingest_markdown_upload", test_ingest_markdown_upload),
        ("test_ingest_txt_upload", test_ingest_txt_upload),
        ("test_unsupported_upload_type_raises", test_unsupported_upload_type_raises),
        ("test_planner_uses_uploaded_document", test_planner_uses_uploaded_document),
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
