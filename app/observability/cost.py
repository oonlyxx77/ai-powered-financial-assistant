"""Cost tracking.

A UsageMeter accumulates token usage per report and converts it to a dollar
cost via a price table. Wrappers (see wrappers.py) report usage to the meter on
every real embedder/LLM call — so a cache HIT records nothing, and the meter's
total reflects only work actually done.

Token counts here are ESTIMATED (chars/4). For exact real costs you'd use the
provider's returned `usage` field or a tokenizer like tiktoken; the estimate is
enough to compare requests, prove caching saves money, and avoid a hard
dependency. Prices drift — verify against the provider's pricing page.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# USD per 1,000,000 tokens. VERIFY current values on the provider's pricing page.
PRICES: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
    "text-embedding-3-large": {"input": 0.13, "output": 0.0},
    # fake/local/unknown models cost nothing
}


def estimate_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


@dataclass
class UsageEvent:
    component: str  # "embedding" | "llm"
    model: str
    input_tokens: int
    output_tokens: int = 0

    def cost_usd(self) -> float:
        p = PRICES.get(self.model, {"input": 0.0, "output": 0.0})
        return (
            self.input_tokens / 1_000_000 * p["input"]
            + self.output_tokens / 1_000_000 * p["output"]
        )


@dataclass
class UsageMeter:
    events: list[UsageEvent] = field(default_factory=list)

    def record(self, component: str, model: str, input_tokens: int, output_tokens: int = 0) -> None:
        self.events.append(UsageEvent(component, model, input_tokens, output_tokens))

    def total_tokens(self) -> int:
        return sum(e.input_tokens + e.output_tokens for e in self.events)

    def cost_usd(self) -> float:
        return round(sum(e.cost_usd() for e in self.events), 6)

    def by_component(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for e in self.events:
            row = out.setdefault(e.component, {"tokens": 0, "cost_usd": 0.0})
            row["tokens"] += e.input_tokens + e.output_tokens
            row["cost_usd"] = round(row["cost_usd"] + e.cost_usd(), 6)
        return out
