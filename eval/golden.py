"""Loader for the golden retrieval eval set."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass


@dataclass
class GoldenExample:
    question: str
    relevant_sources: set[str]


def load_golden(path: str | None = None) -> list[GoldenExample]:
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [
        GoldenExample(
            question=ex["question"],
            relevant_sources=set(ex["relevant_sources"]),
        )
        for ex in raw["examples"]
    ]
