"""Phase 0 chunking: dumb fixed-size character windows with overlap.

This is intentionally naive. Phase 1 is where you replace this with something
smarter (respecting headings/tables, token-aware sizing) and MEASURE whether it
improves retrieval. Keeping it swappable and simple now is the point.
"""
from __future__ import annotations

from .types import Chunk, Document


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk size must be > 0")
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    step = size - overlap
    while start < len(text):
        piece = text[start : start + size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def chunk_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    pieces = chunk_text(doc.text, size, overlap)
    out: list[Chunk] = []
    for i, piece in enumerate(pieces):
        out.append(
            Chunk(
                id=f"{doc.ticker}:{doc.source}:{i}",
                text=piece,
                source=doc.source,
                ticker=doc.ticker,
            )
        )
    return out
