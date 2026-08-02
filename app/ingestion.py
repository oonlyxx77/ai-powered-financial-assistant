"""Ingest user-uploaded documents into `Document`s the planner can research.

Dispatches by file extension:
  - .md          -> split on '## ' headings (same as the sample loader)
  - .txt         -> one Document
  - .pdf         -> extract text with pypdf (lazy import), one Document per page

The planner accepts these via `research(..., extra_documents=docs)`, so an
uploaded 10-K flows through the exact same chunk -> embed -> retrieve path as
the tool-fetched filings. This is the `data_sources.py` seam paying off.

pypdf is imported lazily so this module loads even when it isn't installed;
you'll get a clear message only if you actually try to read a PDF without it.
"""
from __future__ import annotations

import os

from .data_sources import _split_markdown_sections
from .types import Document


def load_uploaded_document(path: str, ticker: str) -> list[Document]:
    ext = os.path.splitext(path)[1].lower()
    ticker = ticker.upper()
    if ext == ".md":
        with open(path, "r", encoding="utf-8") as f:
            return _split_markdown_sections(f.read(), ticker)
    if ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        name = os.path.basename(path)
        return [Document(text=text, source=f"{ticker} — Upload: {name}", ticker=ticker)] if text else []
    if ext == ".pdf":
        return _load_pdf(path, ticker)
    raise ValueError(f"Unsupported upload type: {ext!r} (supported: .pdf, .md, .txt)")


def _load_pdf(path: str, ticker: str) -> list[Document]:
    try:
        from pypdf import PdfReader  # lazy import
    except ImportError as e:
        raise RuntimeError(
            "Reading PDFs requires pypdf. Install it with: pip install pypdf"
        ) from e

    reader = PdfReader(path)
    name = os.path.basename(path)
    docs: list[Document] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    text=text,
                    source=f"{ticker} — Upload: {name} (p.{i})",
                    ticker=ticker,
                )
            )
    return docs
