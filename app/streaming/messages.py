"""(De)serialize a Document to bytes for the message bus.

We stream Documents (the same type filings/news already produce), so the
consumer can feed them into the exact same chunk -> embed -> index path.
JSON keeps it debuggable; Kafka just needs bytes.
"""
from __future__ import annotations

import json

from ..types import Document


def document_to_bytes(doc: Document) -> bytes:
    payload = {"text": doc.text, "source": doc.source, "ticker": doc.ticker}
    return json.dumps(payload).encode("utf-8")


def document_from_bytes(raw: bytes) -> Document:
    d = json.loads(raw.decode("utf-8"))
    return Document(text=d["text"], source=d["source"], ticker=d["ticker"])
