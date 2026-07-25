"""Tests for the Phase 1 eval harness.

Two kinds:
  1. Metric correctness — hand-computed expected values. If these drift, the
     whole eval is untrustworthy, so pin them down.
  2. End-to-end sanity — the harness runs over the real corpus and retrieval
     is meaningfully better than chance.

Run:  python -m tests.test_eval   (or via pytest)
"""
from __future__ import annotations

import math

from app.config import Settings
from app.indexing import build_corpus
from app.providers import make_embedder
from app.retrieval import make_retriever
from eval.golden import load_golden
from eval.metrics import hit_at_k, mrr, ndcg_at_k, recall_at_k, relevance_flags


def test_relevance_flags() -> None:
    flags = relevance_flags(["A", "B", "C"], {"B"})
    assert flags == [False, True, False]


def test_hit_at_k() -> None:
    assert hit_at_k([False, True, False], k=3) == 1.0
    assert hit_at_k([False, True, False], k=1) == 0.0  # relevant is at rank 2
    assert hit_at_k([False, False], k=2) == 0.0


def test_recall_at_k() -> None:
    # 2 relevant sources exist; top-3 retrieves one of them -> recall 0.5
    r = recall_at_k(["X", "B", "Y"], {"A", "B"}, k=3)
    assert r == 0.5


def test_mrr() -> None:
    assert mrr([False, True, False]) == 0.5   # first relevant at rank 2 -> 1/2
    assert mrr([True]) == 1.0
    assert mrr([False, False]) == 0.0


def test_ndcg_at_k() -> None:
    # relevant at rank 1 only, 1 relevant total, k=3
    # dcg = 1/log2(2) = 1.0 ; idcg = 1.0 -> ndcg = 1.0
    assert abs(ndcg_at_k([True, False, False], relevant_count=1, k=3) - 1.0) < 1e-9
    # relevant at rank 2 only -> dcg = 1/log2(3) ; idcg (1 relevant) = 1/log2(2)=1
    expected = (1.0 / math.log2(3)) / 1.0
    assert abs(ndcg_at_k([False, True], relevant_count=1, k=2) - expected) < 1e-9


def _eval_strategy(strategy: str, k: int = 5) -> float:
    """Return hit@k for a strategy over the golden set (real corpus, fake embedder)."""
    settings = Settings(provider_mode="fake", data_dir="data")
    golden = load_golden()
    embedder = make_embedder(settings)
    chunks, store = build_corpus(["AAPL", "MSFT", "NVDA", "JPM"], settings, embedder)
    retriever = make_retriever(
        strategy, embedder=embedder, vector_store=store, chunks=chunks,
        fetch_k=settings.fetch_k, rrf_k=settings.rrf_k,
    )
    hits = 0.0
    for ex in golden:
        results = retriever.retrieve(ex.question, k=k)
        sources = [rc.chunk.source for rc in results]
        if any(s in ex.relevant_sources for s in sources):
            hits += 1
    return hits / len(golden)


def test_harness_runs_and_retrieval_beats_chance() -> None:
    # With ~26 sources, random top-5 hit rate would be low; real retrieval
    # should clear a modest bar comfortably in every strategy.
    for strategy in ["dense", "keyword", "hybrid", "hybrid_rerank"]:
        hit = _eval_strategy(strategy, k=5)
        assert hit >= 0.6, f"{strategy} hit@5 too low: {hit:.3f}"


if __name__ == "__main__":
    tests = [
        ("test_relevance_flags", test_relevance_flags),
        ("test_hit_at_k", test_hit_at_k),
        ("test_recall_at_k", test_recall_at_k),
        ("test_mrr", test_mrr),
        ("test_ndcg_at_k", test_ndcg_at_k),
        ("test_harness_runs_and_retrieval_beats_chance", test_harness_runs_and_retrieval_beats_chance),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
