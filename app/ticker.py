"""Ticker resolution — turn free text into a ticker symbol.

Phase 0/1 used a naive regex that only worked if the user typed the symbol.
This resolves company NAMES too ("research Apple" -> AAPL), in priority order:

  1. explicit $TICKER            ("$NVDA")           -> highest confidence
  2. known company name          ("Apple", "JPMorgan") via a lookup table
  3. bare all-caps token         ("AAPL")            -> regex fallback
  4. (optional) LLM extraction   real mode only, for names not in the table

The lookup table is deliberately small and offline-testable; in production you'd
back it with a proper symbol-search API. LLM extraction is the graceful catch-all.
"""
from __future__ import annotations

import re

# Minimal name -> ticker table. Extend or replace with a real lookup service.
NAME_TO_TICKER: dict[str, str] = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "nvidia": "NVDA",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "jpmorgan chase": "JPM",
    "chase": "JPM",
    "alphabet": "GOOGL",
    "google": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "tesla": "TSLA",
}


class TickerResolver:
    def __init__(self, llm=None) -> None:
        self._llm = llm  # optional; used only as a last resort

    def resolve(self, text: str) -> str | None:
        # 1. explicit $TICKER
        m = re.search(r"\$([A-Za-z]{1,5})\b", text)
        if m:
            return m.group(1).upper()

        # 2. known company name (longest name first to prefer "jpmorgan chase")
        lowered = text.lower()
        for name in sorted(NAME_TO_TICKER, key=len, reverse=True):
            if re.search(rf"\b{re.escape(name)}\b", lowered):
                return NAME_TO_TICKER[name]

        # 3. bare all-caps token
        m = re.search(r"\b([A-Z]{1,5})\b", text)
        if m:
            return m.group(1)

        # 4. optional LLM extraction
        if self._llm is not None:
            return self._llm_extract(text)
        return None

    def _llm_extract(self, text: str) -> str | None:
        system = (
            "Extract the single US stock ticker symbol the user is asking about. "
            "Reply with ONLY the uppercase ticker (e.g. AAPL), or NONE if unclear."
        )
        raw = self._llm.generate(system, text).strip().upper()
        if raw == "NONE" or not re.fullmatch(r"[A-Z]{1,5}", raw):
            return None
        return raw
