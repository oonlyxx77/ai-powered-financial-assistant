"""Tests for the faithfulness eval.

The important one is test_catches_unfaithful_report: a good faithfulness metric
must FLAG a fabricated claim, not just pass everything. If that test didn't
exist, the eval could be silently useless.

Run:  python -m tests.test_faithfulness   (or via pytest)
"""
from __future__ import annotations

from app.config import Settings
from app.pipeline import ResearchPipeline
from app.types import Chunk, Report, RetrievedChunk
from eval.faithfulness import (
    LexicalJudge,
    evaluate_report,
    evaluate_reports,
    extract_claims,
)


def _rc(sid_text: str, source: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(id=source, text=sid_text, source=source, ticker="TEST"),
        score=1.0,
    )


def test_extract_claims_skips_headings_and_sources() -> None:
    md = (
        "## Key Risks\n"
        "The company depends heavily on one product [S1].\n"
        "## Sources\n"
        "- [S1] TEST — Key Risks\n"
    )
    claims = extract_claims(md)
    assert len(claims) == 1
    assert claims[0].section == "Key Risks"
    assert claims[0].citations == [1]
    assert "[S1]" not in claims[0].text  # tags stripped


def test_lexical_judge_supported_and_not() -> None:
    j = LexicalJudge(threshold=0.6)
    evidence = "Apple depends heavily on the iphone for the majority of revenue."
    assert j.judge("Apple depends heavily on the iphone for revenue", evidence).supported
    assert not j.judge("Apple is building electric cars in Berlin factories", evidence).supported


def test_faithful_report_scores_high() -> None:
    # claim is a substring of the cited evidence -> supported
    evidence = "The company faces regulatory scrutiny in the united states and europe."
    report = Report(
        ticker="TEST",
        question="risks?",
        markdown="## Key Risks\nThe company faces regulatory scrutiny in the united states [S1].",
        sources=["TEST — Key Risks"],
        retrieved=[_rc(evidence, "TEST — Key Risks")],
    )
    n_claims, n_cited, n_supported, n_dangling = evaluate_report(report, LexicalJudge())
    assert n_cited == 1 and n_supported == 1 and n_dangling == 0


def test_catches_unfaithful_report() -> None:
    # claim cites [S1] but S1 says nothing of the sort -> must be flagged
    evidence = "The company sells smartphones and cloud services worldwide."
    report = Report(
        ticker="TEST",
        question="risks?",
        markdown="## Key Risks\nRevenue collapsed forty percent after a factory fire in Chile [S1].",
        sources=["TEST — Business Overview"],
        retrieved=[_rc(evidence, "TEST — Business Overview")],
    )
    _, n_cited, n_supported, _ = evaluate_report(report, LexicalJudge())
    assert n_cited == 1
    assert n_supported == 0, "unfaithful claim should NOT be counted as supported"


def test_catches_dangling_citation() -> None:
    # cites [S5] but only 1 source retrieved -> dangling, unsupported
    report = Report(
        ticker="TEST",
        question="risks?",
        markdown="## Key Risks\nThe company faces many serious risks this year [S5].",
        sources=["TEST — Key Risks"],
        retrieved=[_rc("some evidence text about risks", "TEST — Key Risks")],
    )
    _, n_cited, n_supported, n_dangling = evaluate_report(report, LexicalJudge())
    assert n_dangling == 1 and n_supported == 0


def test_end_to_end_fake_pipeline_is_faithful() -> None:
    # The fake LLM copies from cited chunks, so faithfulness should be high.
    p = ResearchPipeline(Settings(provider_mode="fake", data_dir="data"))
    reports = [p.research("risks and opportunities for AAPL?", ticker="AAPL")]
    summary = evaluate_reports(reports, LexicalJudge())
    assert summary.n_cited_claims > 0
    assert summary.faithfulness >= 0.8, f"fake pipeline faithfulness low: {summary.faithfulness}"


if __name__ == "__main__":
    tests = [
        ("test_extract_claims_skips_headings_and_sources", test_extract_claims_skips_headings_and_sources),
        ("test_lexical_judge_supported_and_not", test_lexical_judge_supported_and_not),
        ("test_faithful_report_scores_high", test_faithful_report_scores_high),
        ("test_catches_unfaithful_report", test_catches_unfaithful_report),
        ("test_catches_dangling_citation", test_catches_dangling_citation),
        ("test_end_to_end_fake_pipeline_is_faithful", test_end_to_end_fake_pipeline_is_faithful),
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
