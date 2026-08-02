"""Real tools.

RealFilingsTool is IMPLEMENTED against SEC EDGAR (free, no API key). News and
market remain templates — they need a vendor + key you choose (and that is NOT
your OpenAI key; the OpenAI key powers the LLM/embeddings, not data fetching).

The network-touching parts of the EDGAR tool are thin; the parsing logic is
factored into pure functions (parse_cik_from_tickers, find_latest_form,
build_document_url, html_to_text) so it can be unit-tested offline. `requests`
is imported lazily so this module loads without it installed.
"""
from __future__ import annotations

import html
import re

from ..types import Document
from .base import Tool, ToolResult

# --- pure, offline-testable helpers -----------------------------------------
def parse_cik_from_tickers(data: dict, ticker: str) -> str | None:
    """company_tickers.json -> zero-padded 10-digit CIK for a ticker."""
    ticker = ticker.upper()
    for row in data.values():
        if str(row.get("ticker", "")).upper() == ticker:
            return str(row["cik_str"]).zfill(10)
    return None


def find_latest_form(submissions: dict, form_type: str = "10-K") -> dict | None:
    """Find the most recent filing of a given form type in the submissions JSON.
    The recent-filings arrays are parallel and newest-first."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    for i, form in enumerate(forms):
        if form == form_type:
            return {
                "accession": recent["accessionNumber"][i],
                "primary_document": recent["primaryDocument"][i],
                "filing_date": recent["filingDate"][i],
            }
    return None


def build_document_url(cik: str, accession: str, primary_document: str) -> str:
    acc_nodash = accession.replace("-", "")
    return (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{acc_nodash}/{primary_document}"
    )


def html_to_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style)\b.*?>.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    text = html.unescape(raw)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# --- the tool ---------------------------------------------------------------
class RealFilingsTool(Tool):
    name = "filings"

    _TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
    _SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

    def __init__(self, user_agent: str, max_chars: int = 60000) -> None:
        self._user_agent = user_agent
        self._max_chars = max_chars

    def _get_json(self, url: str):
        import requests

        resp = requests.get(url, headers={"User-Agent": self._user_agent}, timeout=20)
        resp.raise_for_status()
        return resp.json()

    def _get_text(self, url: str) -> str:
        import requests

        resp = requests.get(url, headers={"User-Agent": self._user_agent}, timeout=30)
        resp.raise_for_status()
        return resp.text

    def _fetch(self, ticker: str) -> ToolResult:
        ticker = ticker.upper()
        cik = parse_cik_from_tickers(self._get_json(self._TICKERS_URL), ticker)
        if not cik:
            return ToolResult.failure(self.name, f"no CIK found for {ticker}")

        submissions = self._get_json(self._SUBMISSIONS_URL.format(cik=cik))
        latest = find_latest_form(submissions, "10-K")
        if not latest:
            return ToolResult.failure(self.name, f"no recent 10-K for {ticker}")

        url = build_document_url(cik, latest["accession"], latest["primary_document"])
        text = html_to_text(self._get_text(url))
        if self._max_chars:
            text = text[: self._max_chars]

        doc = Document(
            text=text,
            source=f"{ticker} — 10-K ({latest['filing_date']})",
            ticker=ticker,
        )
        return ToolResult(tool=self.name, ok=True, documents=[doc])


class RealNewsTool(Tool):
    """Company news via Finnhub (/company-news). News is TEXT -> flows into RAG.

    One Finnhub key powers both this and RealMarketTool. Parsing is factored into
    parse_news() so it's unit-tested offline; only the HTTP call needs network.
    """

    name = "news"
    _URL = "https://finnhub.io/api/v1/company-news"

    def __init__(self, api_key: str = "", lookback_days: int = 14, limit: int = 6) -> None:
        self._api_key = api_key
        self._lookback_days = lookback_days
        self._limit = limit

    def _fetch(self, ticker: str) -> ToolResult:
        if not self._api_key:
            return ToolResult.failure(self.name, "FINNHUB_API_KEY not set")
        import datetime as _dt

        import requests

        today = _dt.date.today()
        frm = today - _dt.timedelta(days=self._lookback_days)
        resp = requests.get(
            self._URL,
            params={
                "symbol": ticker.upper(),
                "from": frm.isoformat(),
                "to": today.isoformat(),
                "token": self._api_key,
            },
            timeout=20,
        )
        resp.raise_for_status()
        docs = parse_news(resp.json(), ticker.upper(), self._limit)
        if not docs:
            return ToolResult.failure(self.name, "no recent news returned")
        return ToolResult(tool=self.name, ok=True, documents=docs)


class RealMarketTool(Tool):
    """Market snapshot via Finnhub (/quote + /stock/metric). Structured data ->
    injected into the prompt, not retrieved. Parsing factored into parse_market()."""

    name = "market"
    _QUOTE_URL = "https://finnhub.io/api/v1/quote"
    _METRIC_URL = "https://finnhub.io/api/v1/stock/metric"

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key

    def _fetch(self, ticker: str) -> ToolResult:
        if not self._api_key:
            return ToolResult.failure(self.name, "FINNHUB_API_KEY not set")
        import requests

        ticker = ticker.upper()
        quote = requests.get(
            self._QUOTE_URL, params={"symbol": ticker, "token": self._api_key}, timeout=20
        )
        quote.raise_for_status()
        metric = requests.get(
            self._METRIC_URL,
            params={"symbol": ticker, "metric": "all", "token": self._api_key},
            timeout=20,
        )
        metric.raise_for_status()
        snapshot = parse_market(ticker, quote.json(), metric.json())
        return ToolResult(tool=self.name, ok=True, market=snapshot)


# --- pure Finnhub parsers (offline-testable) --------------------------------
def parse_news(articles: list, ticker: str, limit: int) -> list[Document]:
    docs: list[Document] = []
    for a in articles[:limit]:
        headline = (a.get("headline") or "").strip()
        summary = (a.get("summary") or "").strip()
        source = (a.get("source") or "Finnhub").strip()
        text = f"{headline}. {summary}".strip(". ") if summary else headline
        if not text:
            continue
        docs.append(
            Document(text=text, source=f"{ticker} — News: {source}", ticker=ticker)
        )
    return docs


def format_market_cap(millions) -> str | None:
    """Finnhub reports market cap in millions of USD."""
    if not millions:
        return None
    if millions >= 1_000_000:
        return f"{millions / 1_000_000:.2f}T"
    if millions >= 1_000:
        return f"{millions / 1_000:.2f}B"
    return f"{millions:.0f}M"


def parse_market(ticker: str, quote: dict, metric_resp: dict) -> "MarketSnapshot":
    from .base import MarketSnapshot

    m = (metric_resp or {}).get("metric", {}) or {}
    price = (quote or {}).get("c")
    pe = m.get("peTTM") or m.get("peBasicExclExtraTTM") or m.get("peNormalizedAnnual")
    high, low = m.get("52WeekHigh"), m.get("52WeekLow")
    week52 = f"{low} - {high}" if high is not None and low is not None else None
    return MarketSnapshot(
        ticker=ticker,
        price=price if price else None,
        pe_ratio=round(pe, 2) if isinstance(pe, (int, float)) else None,
        market_cap=format_market_cap(m.get("marketCapitalization")),
        week52_range=week52,
        note="Data via Finnhub (free tier may be delayed ~15 min).",
    )
