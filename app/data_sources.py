"""Where documents come from.

Phase 0: read a local markdown file per ticker and split on '## ' headings so
each section becomes its own Document with a readable source label.

This module is the SEAM for later phases:
  - Phase 2 replaces/extends this with real PDF parsing and a news/market API.
  - The rest of the pipeline never changes, because it only sees `Document`s.
"""
from __future__ import annotations

import os

from .types import Document


def load_documents_for_ticker(ticker: str, data_dir: str) -> list[Document]:
    path = os.path.join(data_dir, f"{ticker.upper()}_sample.md")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No sample document for ticker {ticker!r} at {path}. "
            f"(Phase 0 only ships a sample for AAPL.)"
        )
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    return _split_markdown_sections(raw, ticker)


def _split_markdown_sections(raw: str, ticker: str) -> list[Document]:
    """Split on '## ' section headers. Each section -> one Document."""
    docs: list[Document] = []
    current_title = "General"
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            docs.append(
                Document(
                    text=body,
                    source=f"{ticker.upper()} — {current_title}",
                    ticker=ticker.upper(),
                )
            )

    for line in raw.splitlines():
        if line.startswith("## "):
            flush()
            current_title = line[3:].strip()
            current_lines = []
        elif line.startswith("# "):
            continue  # skip the top-level title
        else:
            current_lines.append(line)
    flush()
    return docs
