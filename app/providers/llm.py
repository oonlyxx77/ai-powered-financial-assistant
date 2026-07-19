"""LLM providers.

- LLM:        interface: generate(system, user) -> str.
- FakeLLM:    offline, deterministic. It reads the SAME prompt a real model would
              get (question + numbered [S#] source blocks + required section
              list), then fills each section from the best-matching source and
              cites it inline as [S#]. This proves the grounded-generation +
              citation wiring end-to-end with no API key.
- OpenAILLM:  the real thing. Implement one method; nothing else changes.

Because fake and real consume the *identical* prompt string, your prompt is
exercised by tests offline before it ever hits a paid model.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod

_SOURCE_BLOCK_RE = re.compile(
    r"\[S(?P<id>\d+)\]\s*(?P<label>.+?)\n(?P<body>.*?)(?=\n\[S\d+\]|\Z)",
    re.DOTALL,
)
_SECTION_LINE_RE = re.compile(r"^\s*-\s+(.+?)\s*$", re.MULTILINE)

# Heuristic routing hints used ONLY by the fake to pick a source per section.
# A real model ignores all of this.
_SECTION_HINTS: dict[str, list[str]] = {
    "risk": ["risk", "regulatory", "competition", "dependent", "tariff", "china"],
    "bear": ["risk", "regulatory", "competition", "dependent", "slowing"],
    "opportunit": ["opportunity", "growth", "expansion", "emerging", "services"],
    "bull": ["opportunity", "growth", "services", "installed base", "catalyst"],
    "news": ["news", "regulators", "reports", "analysts", "recent"],
    "market": ["market", "multiple", "price-to-earnings", "volatility", "trades"],
    "business": ["designs", "iphone", "services", "segment", "products"],
    "overview": ["designs", "iphone", "services", "segment", "products"],
    "summary": ["revenue", "services", "iphone", "growth", "margin"],
}


class LLM(ABC):
    @abstractmethod
    def generate(self, system: str, user: str) -> str:
        raise NotImplementedError


class FakeLLM(LLM):
    def generate(self, system: str, user: str) -> str:
        sources = self._parse_sources(user)
        sections = self._parse_sections(user)
        if not sections:
            sections = ["Executive Summary", "Business Overview", "Sources"]

        out: list[str] = []
        for section in sections:
            if section.lower().startswith("source"):
                out.append(self._render_sources_section(sources))
                continue
            out.append(f"## {section}\n{self._render_section(section, sources)}")
        return "\n\n".join(out)

    def _parse_sources(self, user: str) -> list[tuple[int, str, str]]:
        found = []
        for m in _SOURCE_BLOCK_RE.finditer(user):
            found.append(
                (int(m.group("id")), m.group("label").strip(), m.group("body").strip())
            )
        return found

    def _parse_sections(self, user: str) -> list[str]:
        # Sections are listed under a "SECTIONS:" marker as "- Name" lines.
        marker = user.find("SECTIONS:")
        if marker == -1:
            return []
        tail = user[marker:]
        return [m.group(1).strip() for m in _SECTION_LINE_RE.finditer(tail)]

    def _render_section(self, section: str, sources: list[tuple[int, str, str]]) -> str:
        hints = self._hints_for(section)
        best = self._best_source(sources, hints)
        if best is None:
            return "_Insufficient information in the provided sources._"
        sid, label, body = best
        sentence = self._first_sentences(body, n=2)
        return f"{sentence} [S{sid}]"

    def _hints_for(self, section: str) -> list[str]:
        name = section.lower()
        for key, hints in _SECTION_HINTS.items():
            if key in name:
                return hints
        return name.split()

    def _best_source(self, sources, hints):
        best = None
        best_score = 0.0
        for sid, label, body in sources:
            hay = (label + " " + body).lower()
            score = sum(hay.count(h) for h in hints)
            if score > best_score:
                best_score = score
                best = (sid, label, body)
        return best

    @staticmethod
    def _first_sentences(text: str, n: int) -> str:
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(parts[:n]).strip()

    @staticmethod
    def _render_sources_section(sources) -> str:
        lines = ["## Sources"]
        for sid, label, _body in sources:
            lines.append(f"- [S{sid}] {label}")
        return "\n".join(lines)


class OpenAILLM(LLM):
    """Real LLM provider.

    NOTE: verify the current OpenAI SDK + model name before relying on this.
    """

    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def generate(self, system: str, user: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""
