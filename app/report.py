"""Report specification + prompt construction.

This is the single source of truth for:
  1. WHICH sections the report has.
  2. The EXACT prompt (system + user) we hand to the LLM provider.

Keeping prompt-building here (not scattered in the pipeline) means your prompt
is a reviewable, testable artifact — which matters a lot once you add the
faithfulness eval in Phase 1.
"""
from __future__ import annotations

from .types import RetrievedChunk

SECTIONS: list[str] = [
    "Executive Summary",
    "Business Overview",
    "Key Opportunities",
    "Key Risks",
    "Recent News Context",
    "Market Snapshot",
    "Bull Case",
    "Bear Case",
    "Sources",
]

SYSTEM_PROMPT = (
    "You are a financial research assistant. You write concise, structured "
    "equity research notes STRICTLY from the provided source excerpts. "
    "Every factual claim must be supported by a source and cited inline using "
    "its [S#] tag. If the sources do not support a section, say so explicitly "
    "rather than inventing information. This is research, not financial advice."
)


def build_prompt(
    question: str,
    retrieved: list[RetrievedChunk],
    unavailable: list[str] | None = None,
) -> tuple[str, str]:
    """Return (system, user). Source blocks are numbered [S1], [S2], ... so the
    model (real or fake) can cite them, and so we can later check that every
    citation maps to a real retrieved chunk (faithfulness eval).

    `unavailable` names data sources that could not be fetched, so the model can
    say so explicitly rather than fabricating that section."""
    source_blocks = []
    for i, rc in enumerate(retrieved, start=1):
        source_blocks.append(f"[S{i}] {rc.chunk.source}\n{rc.chunk.text}")
    sources_text = "\n\n".join(source_blocks) if source_blocks else "(no sources)"

    sections_list = "\n".join(f"- {s}" for s in SECTIONS)

    unavailable_note = ""
    if unavailable:
        unavailable_note = (
            f"\nUNAVAILABLE SOURCES (could not be fetched): {', '.join(unavailable)}. "
            f"In the relevant section, state clearly that this data was "
            f"unavailable; do NOT invent it.\n"
        )

    user = (
        f"QUESTION:\n{question}\n\n"
        f"SOURCE EXCERPTS (cite these as [S#]):\n{sources_text}\n"
        f"{unavailable_note}\n"
        f"Write the research note using EXACTLY these markdown H2 sections, in "
        f"this order. Cite sources inline as [S#].\n\n"
        f"SECTIONS:\n{sections_list}\n"
    )
    return SYSTEM_PROMPT, user


def sources_list(retrieved: list[RetrievedChunk]) -> list[str]:
    """Human-readable source list, deduplicated, in retrieval order."""
    seen = set()
    out = []
    for rc in retrieved:
        if rc.chunk.source not in seen:
            seen.add(rc.chunk.source)
            out.append(rc.chunk.source)
    return out
