"""Retrieval metrics.

Given, for one query, the ranked list of retrieved chunks and the set of
relevant source labels, we reduce each result to a boolean "is this relevant?"
and compute standard IR metrics. Averaging over all queries gives the report.

Definitions (all @k = considering only the top k results):
  hit@k     : 1 if at least one relevant result appears in the top k, else 0.
              (a.k.a. "did we retrieve anything useful at all?")
  recall@k  : (# distinct relevant sources found in top k) / (# relevant sources).
              (of everything we SHOULD have found, what fraction did we?)
  MRR       : 1 / (rank of the first relevant result), 0 if none. Rewards
              putting a relevant result high.
  nDCG@k    : rank-discounted gain, normalized to [0,1]. Rewards relevant
              results appearing earlier; the standard "ranking quality" metric.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def relevance_flags(retrieved_sources: list[str], relevant: set[str]) -> list[bool]:
    return [src in relevant for src in retrieved_sources]


def hit_at_k(flags: list[bool], k: int) -> float:
    return 1.0 if any(flags[:k]) else 0.0


def recall_at_k(retrieved_sources: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    found = {s for s in retrieved_sources[:k] if s in relevant}
    return len(found) / len(relevant)


def mrr(flags: list[bool]) -> float:
    for i, rel in enumerate(flags):
        if rel:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(flags: list[bool], relevant_count: int, k: int) -> float:
    dcg = 0.0
    for i, rel in enumerate(flags[:k]):
        if rel:
            dcg += 1.0 / math.log2(i + 2)  # gain 1, discounted by rank
    ideal_hits = min(relevant_count, k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0


@dataclass
class MetricSummary:
    n: int
    hit_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    k: int

    def as_row(self) -> str:
        return (
            f"Hit@{self.k}={self.hit_at_k:.3f}  "
            f"Recall@{self.k}={self.recall_at_k:.3f}  "
            f"MRR={self.mrr:.3f}  "
            f"nDCG@{self.k}={self.ndcg_at_k:.3f}"
        )


def summarize(per_query: list[tuple[list[str], set[str]]], k: int) -> MetricSummary:
    """per_query: list of (retrieved_sources_in_rank_order, relevant_sources)."""
    if not per_query:
        return MetricSummary(0, 0, 0, 0, 0, k)
    hits, recalls, mrrs, ndcgs = [], [], [], []
    for retrieved_sources, relevant in per_query:
        flags = relevance_flags(retrieved_sources, relevant)
        hits.append(hit_at_k(flags, k))
        recalls.append(recall_at_k(retrieved_sources, relevant, k))
        mrrs.append(mrr(flags))
        ndcgs.append(ndcg_at_k(flags, len(relevant), k))
    n = len(per_query)
    return MetricSummary(
        n=n,
        hit_at_k=sum(hits) / n,
        recall_at_k=sum(recalls) / n,
        mrr=sum(mrrs) / n,
        ndcg_at_k=sum(ndcgs) / n,
        k=k,
    )
