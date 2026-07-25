"""Faithfulness evaluation — the generation-side eval that closes Phase 1.

Retrieval eval (eval/run.py) asks "did we fetch the right chunks?". This asks
the other half: "does the generated report actually SAY only things its cited
sources support?" For a finance assistant, an ungrounded-but-confident claim is
the worst failure mode, so this is the metric that matters most.

Two things get measured per report:
  - citation_coverage : of the substantive claim-sentences, what fraction carry
                        at least one [S#] citation? (Are claims sourced at all?)
  - faithfulness      : of the CITED claims, what fraction are actually supported
                        by the cited chunk(s)? (Is the citation honest?)
Plus a count of DANGLING citations ([S#] pointing outside what was retrieved) —
the Phase 0 range-check, now folded in as an automatic faithfulness failure.

The "judge" that decides support is behind an interface, same pattern as our
providers:
  - LexicalJudge : offline, deterministic. Approximates entailment by content-
                   word overlap. Enough to run + test the whole thing with no key.
  - LLMJudge     : the real thing. Asks an LLM "is this claim supported by this
                   evidence? SUPPORTED/UNSUPPORTED". One class; nothing else changes.

Note: in fake-LLM mode the generator literally copies sentences out of the cited
chunk, so faithfulness is ~1.0 by construction. That proves the WIRING. Real
unfaithfulness only appears with a real LLM that paraphrases or invents — which
is exactly what LLMJudge is for. (The tests include a hand-crafted unfaithful
report to prove the eval actually catches it.)
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from app.types import Report

_CITE_RE = re.compile(r"\[S(\d+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "being", "as", "by", "that", "this",
    "it", "its", "at", "from", "has", "have", "had", "can", "could", "may", "might",
    "will", "would", "than", "which", "their", "they", "these", "those", "some",
    "more", "most", "given", "also", "into",
}


def _content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) >= 3]


# --- judges -----------------------------------------------------------------
@dataclass
class Verdict:
    supported: bool
    detail: str = ""


class FaithfulnessJudge(ABC):
    @abstractmethod
    def judge(self, claim: str, evidence: str) -> Verdict:
        raise NotImplementedError


class LexicalJudge(FaithfulnessJudge):
    """Approximate entailment by content-word overlap.

    Supported iff most of the claim's content words appear in the evidence.
    Crude, but it runs offline and is a faithful stand-in for the mechanism.
    """

    def __init__(self, threshold: float = 0.6) -> None:
        self._threshold = threshold

    def judge(self, claim: str, evidence: str) -> Verdict:
        claim_tokens = _content_tokens(claim)
        if not claim_tokens:
            return Verdict(True, "no content words to check")
        evidence_tokens = set(_content_tokens(evidence))
        present = sum(1 for t in claim_tokens if t in evidence_tokens)
        ratio = present / len(claim_tokens)
        return Verdict(ratio >= self._threshold, f"overlap={ratio:.2f}")


class LLMJudge(FaithfulnessJudge):
    """Real judge: ask an LLM whether the evidence supports the claim."""

    _SYSTEM = (
        "You are a strict fact-checker. Given a CLAIM and EVIDENCE, decide whether "
        "the evidence directly supports the claim. Reply with exactly one word: "
        "SUPPORTED or UNSUPPORTED."
    )

    def __init__(self, llm) -> None:  # llm: app.providers.llm.LLM
        self._llm = llm

    def judge(self, claim: str, evidence: str) -> Verdict:
        user = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence}\n\nAnswer SUPPORTED or UNSUPPORTED."
        raw = self._llm.generate(self._SYSTEM, user).strip().upper()
        supported = "SUPPORTED" in raw and "UNSUPPORTED" not in raw
        return Verdict(supported, raw[:40])


# --- claim extraction -------------------------------------------------------
@dataclass
class Claim:
    section: str
    text: str            # sentence with [S#] tags stripped
    citations: list[int]  # the S# numbers cited


def extract_claims(report_markdown: str) -> list[Claim]:
    """Pull substantive claim-sentences out of the report, skipping headings and
    the Sources list. Trailing citations that the sentence-splitter separates
    (e.g. 'Sentence. [S1]') are re-attached to the sentence they follow."""
    claims: list[Claim] = []
    section = "(top)"
    in_sources = False
    last_claim: Claim | None = None
    for line in report_markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            section = stripped[3:].strip()
            in_sources = section.lower().startswith("source")
            last_claim = None
            continue
        if in_sources or not stripped or stripped.startswith("#"):
            continue
        for piece in _SENT_SPLIT_RE.split(stripped):
            s = piece.strip()
            if not s or (s.startswith("_") and s.endswith("_")):
                continue
            cites = [int(x) for x in _CITE_RE.findall(s)]
            text = _CITE_RE.sub("", s).strip()
            has_content = len(text) >= 12 and len(_content_tokens(text)) >= 2
            if has_content:
                claim = Claim(section=section, text=text, citations=list(cites))
                claims.append(claim)
                last_claim = claim
            elif cites and last_claim is not None:
                # orphan fragment that's just a citation -> bind to previous claim
                last_claim.citations.extend(cites)
    return claims


# --- evaluation -------------------------------------------------------------
@dataclass
class FaithfulnessSummary:
    n_reports: int
    n_claims: int
    n_cited_claims: int
    n_supported: int
    n_dangling: int

    @property
    def citation_coverage(self) -> float:
        return self.n_cited_claims / self.n_claims if self.n_claims else 0.0

    @property
    def faithfulness(self) -> float:
        return self.n_supported / self.n_cited_claims if self.n_cited_claims else 0.0

    def as_lines(self) -> list[str]:
        return [
            f"reports evaluated : {self.n_reports}",
            f"claim sentences   : {self.n_claims}",
            f"cited claims      : {self.n_cited_claims}",
            f"citation coverage : {self.citation_coverage:.3f}  (cited / all claims)",
            f"faithfulness      : {self.faithfulness:.3f}  (supported / cited claims)",
            f"dangling citations: {self.n_dangling}",
        ]


def evaluate_report(report: Report, judge: FaithfulnessJudge) -> tuple[int, int, int, int]:
    """Return (n_claims, n_cited, n_supported, n_dangling) for one report."""
    claims = extract_claims(report.markdown)
    n_sources = len(report.retrieved)
    n_cited = n_supported = n_dangling = 0
    for claim in claims:
        if not claim.citations:
            continue
        n_cited += 1
        evidence_parts: list[str] = []
        dangling = False
        for sid in claim.citations:
            if 1 <= sid <= n_sources:
                evidence_parts.append(report.retrieved[sid - 1].chunk.text)
            else:
                dangling = True
        if dangling:
            n_dangling += 1
            continue  # dangling citation -> automatically unsupported
        verdict = judge.judge(claim.text, "\n".join(evidence_parts))
        if verdict.supported:
            n_supported += 1
    return len(claims), n_cited, n_supported, n_dangling


def evaluate_reports(reports: list[Report], judge: FaithfulnessJudge) -> FaithfulnessSummary:
    tot_claims = tot_cited = tot_supported = tot_dangling = 0
    for r in reports:
        c, ci, s, d = evaluate_report(r, judge)
        tot_claims += c
        tot_cited += ci
        tot_supported += s
        tot_dangling += d
    return FaithfulnessSummary(
        n_reports=len(reports),
        n_claims=tot_claims,
        n_cited_claims=tot_cited,
        n_supported=tot_supported,
        n_dangling=tot_dangling,
    )


# --- runner -----------------------------------------------------------------
def _main() -> None:
    import argparse

    from app.config import Settings
    from app.pipeline import ResearchPipeline

    ap = argparse.ArgumentParser(description="Faithfulness eval over generated reports.")
    ap.add_argument("--judge", choices=["lexical", "llm"], default="lexical")
    args = ap.parse_args()

    settings = Settings(provider_mode="fake", data_dir="data")
    pipeline = ResearchPipeline(settings)

    questions = [
        ("AAPL", "What are the key risks and opportunities for AAPL?"),
        ("MSFT", "What are the risks and growth drivers for MSFT?"),
        ("NVDA", "What is the bull and bear case for NVDA?"),
        ("JPM", "How do interest rates and credit risk affect JPM?"),
    ]
    reports = [pipeline.research(q, ticker=t) for t, q in questions]

    if args.judge == "llm":
        judge: FaithfulnessJudge = LLMJudge(pipeline.llm)
    else:
        judge = LexicalJudge()

    summary = evaluate_reports(reports, judge)
    print(f"Faithfulness eval | judge={args.judge} | "
          f"embedder={settings.embedding_provider} | llm={settings.provider_mode}\n")
    for line in summary.as_lines():
        print("  " + line)
    print(
        "\nNote: with the fake LLM, claims are copied from cited chunks, so "
        "faithfulness is ~1.0 by construction — this proves the eval wiring. "
        "Run with a real LLM (PROVIDER_MODE=openai) and --judge llm to measure "
        "a real model's grounding."
    )


if __name__ == "__main__":
    _main()
