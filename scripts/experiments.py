"""
Phase 0 study experiments.

Run ALL of them:
    python -m scripts.experiments

Run just one (1-4):
    python -m scripts.experiments 1

These all use fake providers, so they run fully offline with no API key.
The goal is NOT to read the output once — it's to CHANGE a line, re-run, and
watch the numbers move. Suggestions for what to change are marked "TRY:".
"""
from __future__ import annotations

import sys
from pathlib import Path

# --- make `app` importable no matter how this script is launched -------------
# This file lives in <project_root>/<somefolder>/experiments.py, so the project
# root is its parent's parent. Putting it on sys.path means `from app...` works
# whether you run:  python -m scripts.experiments   OR   python path/to/file.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
# Anchor the sample-data folder to the project root so experiments 2-4 load the
# document regardless of the current working directory.
_DATA_DIR = str(_PROJECT_ROOT / "data")
# -----------------------------------------------------------------------------

import numpy as np

from app.config import Settings
from app.pipeline import ResearchPipeline
from app.providers.embeddings import FakeEmbedder
from app.report import build_prompt


def _header(n: int, title: str) -> None:
    print("\n" + "=" * 70)
    print(f"EXPERIMENT {n}: {title}")
    print("=" * 70)


# ---------------------------------------------------------------------------
def experiment_1() -> None:
    """An embedding is just a vector; similar text -> similar vectors."""
    _header(1, "An embedding is a vector, and similar text scores higher")

    e = FakeEmbedder(dim=256)
    sentences = [
        "apple iphone revenue grew",          # 0
        "apple sales of the iphone increased",  # 1  (means ~ the same as 0)
        "the weather in paris is nice",         # 2  (unrelated)
    ]
    vecs = e.embed(sentences)

    # Vectors are already L2-normalized, so dot product == cosine similarity.
    def cos(i: int, j: int) -> float:
        return float(np.dot(vecs[i], vecs[j]))

    print(f"vector length (dimensions): {len(vecs[0])}")
    print(f"first 8 numbers of sentence 0: {[round(x,2) for x in vecs[0][:8]]}")
    print()
    print(f"  sim(0,1) two finance sentences : {cos(0,1):.3f}   <- HIGH")
    print(f"  sim(0,2) finance vs weather    : {cos(0,2):.3f}   <- LOW")
    print()
    print("WHAT TO NOTICE: an embedding is just a list of numbers. Sentences")
    print("that share words/meaning point in a similar direction, so their")
    print("dot product (cosine similarity) is higher. That single number is")
    print("how retrieval decides what is 'relevant'.")
    print("\nTRY: change sentence 2 to another finance sentence and re-run —")
    print("     sim(0,2) should jump up.")


# ---------------------------------------------------------------------------
def experiment_2() -> None:
    """Similarity search = score the query against every chunk, take top-k."""
    _header(2, "Retrieval = rank all chunks by similarity to the query")

    p = ResearchPipeline(Settings(provider_mode="fake", data_dir=_DATA_DIR))
    n = p.ingest("AAPL")
    print(f"ingested {n} chunks for AAPL\n")

    queries = [
        "regulatory and china supply chain risks",
        "growth opportunities in services and india",
    ]
    for q in queries:
        qv = p.embedder.embed([q])[0]
        results = p.vector_store.search(qv, k=3)
        print(f"QUERY: {q}")
        for rc in results:
            print(f"   {rc.score:.3f}  {rc.chunk.source}")
        print()

    print("WHAT TO NOTICE: same documents, different query -> different chunks")
    print("rise to the top. The risk query surfaces 'Key Risks'; the growth")
    print("query surfaces 'Key Opportunities'. Nothing changed but the wording.")
    print("\nTRY: write your own query, or bump k to 5 to see more of the ranking.")


# ---------------------------------------------------------------------------
def experiment_3() -> None:
    """The 'LLM' just receives a plain string. Print it to kill the magic."""
    _header(3, "The prompt is a plain string — retrieved chunks are pasted in")

    p = ResearchPipeline(Settings(provider_mode="fake", data_dir=_DATA_DIR))
    p.ingest("AAPL")

    question = "What are the risks for AAPL?"
    qv = p.embedder.embed([question])[0]
    retrieved = p.vector_store.search(qv, k=3)
    system, user = build_prompt(question, retrieved)

    print("----- SYSTEM PROMPT -----")
    print(system)
    print("\n----- USER PROMPT (this entire string is what the model sees) -----")
    print(user)
    print("----- END PROMPT -----\n")
    print("WHAT TO NOTICE: the model is NOT querying a database. The retrieved")
    print("chunks are literally concatenated into the prompt as [S1], [S2], ...")
    print("Everything you improve in Phase 1 (better chunks, better retrieval,")
    print("better instructions) is about making THIS STRING better.")
    print("\nTRY: change k above from 3 to 1, then to 6, and watch the prompt")
    print("     grow/shrink. More context isn't always better — that's the")
    print("     tradeoff Phase 1 measures.")


# ---------------------------------------------------------------------------
def experiment_4() -> None:
    """Chunk size is a tradeoff you can feel."""
    _header(4, "Chunking tradeoff: too small fragments, too big dilutes")

    query = "regulatory and china supply chain risks"

    for size in (120, 800, 5000):
        settings = Settings(
            provider_mode="fake",
            data_dir=_DATA_DIR,
            chunk_size_chars=size,
            chunk_overlap_chars=min(50, size // 4),
        )
        p = ResearchPipeline(settings)
        n = p.ingest("AAPL")
        qv = p.embedder.embed([query])[0]
        top = p.vector_store.search(qv, k=1)[0]
        preview = top.chunk.text[:90].replace("\n", " ")
        print(f"chunk_size={size:<5} -> {n:>2} chunks | top score {top.score:.3f}")
        print(f"                     top chunk: \"{preview}...\"")
        print()

    print("WHAT TO NOTICE: tiny chunks -> many fragments, the 'best' one is a")
    print("sentence sliver. Huge chunks -> one giant blob that scores 'relevant'")
    print("but is mostly unrelated text the model must wade through. There's a")
    print("sweet spot in the middle. This is exactly what Phase 1 tunes and")
    print("MEASURES instead of guessing.")
    print("\nTRY: add 300 and 1500 to the size list and compare.")


EXPERIMENTS = {1: experiment_1, 2: experiment_2, 3: experiment_3, 4: experiment_4}


def main() -> None:
    if len(sys.argv) > 1:
        which = int(sys.argv[1])
        EXPERIMENTS[which]()
    else:
        for fn in EXPERIMENTS.values():
            fn()


if __name__ == "__main__":
    main()
