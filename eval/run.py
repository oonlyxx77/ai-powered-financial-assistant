"""Phase 1 eval runner.

Builds the corpus once, then evaluates every retrieval strategy over the golden
question set and prints a comparison table. This is the Phase 1 deliverable:
numbers that show which strategy retrieves best.

Run:
    python -m eval.run
    python -m eval.run --k 3
"""
from __future__ import annotations

import argparse

from app.config import Settings
from app.indexing import build_corpus
from app.providers import make_embedder
from app.retrieval import make_retriever

from .golden import load_golden
from .metrics import summarize

TICKERS = ["AAPL", "MSFT", "NVDA", "JPM"]
STRATEGIES = ["dense", "keyword", "hybrid", "hybrid_rerank"]


def run(k: int, settings: Settings) -> None:
    golden = load_golden()
    embedder = make_embedder(settings)
    chunks, store = build_corpus(TICKERS, settings, embedder)

    print(f"Corpus: {len(chunks)} chunks from {len(TICKERS)} tickers")
    print(f"Eval set: {len(golden)} questions | embedder={settings.embedding_provider}")
    print(f"Metric cutoff: k={k}\n")

    header = f"{'strategy':<16} {'Hit@k':>7} {'Recall@k':>9} {'MRR':>7} {'nDCG@k':>7}"
    print(header)
    print("-" * len(header))

    baseline = None
    for strategy in STRATEGIES:
        retriever = make_retriever(
            strategy,
            embedder=embedder,
            vector_store=store,
            chunks=chunks,
            fetch_k=settings.fetch_k,
            rrf_k=settings.rrf_k,
        )
        per_query = []
        for ex in golden:
            results = retriever.retrieve(ex.question, k=k)
            retrieved_sources = [rc.chunk.source for rc in results]
            per_query.append((retrieved_sources, ex.relevant_sources))
        s = summarize(per_query, k=k)
        if baseline is None:
            baseline = s
        delta = ""
        if strategy != "dense":
            d = s.recall_at_k - baseline.recall_at_k
            delta = f"  (recall {d:+.3f} vs dense)"
        print(
            f"{strategy:<16} {s.hit_at_k:>7.3f} {s.recall_at_k:>9.3f} "
            f"{s.mrr:>7.3f} {s.ndcg_at_k:>7.3f}{delta}"
        )

    print(
        "\nRead the table top-to-bottom: 'dense' is the Phase 0 baseline; each "
        "row below should show whether that technique helped, hurt, or was flat."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="top-k cutoff for metrics")
    ap.add_argument(
        "--embedder",
        choices=["fake", "local", "openai"],
        default="fake",
        help="which embedder to score with. 'local' needs sentence-transformers; "
        "'openai' needs OPENAI_API_KEY. Compare 'fake' vs 'local' to see the flip.",
    )
    args = ap.parse_args()
    settings = Settings(
        provider_mode="fake",          # LLM stays fake; eval doesn't use it
        embedding_provider=args.embedder,
        data_dir="data",
    )
    run(k=args.k, settings=settings)


if __name__ == "__main__":
    main()
