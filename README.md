# Financial Research Assistant — Phase 0

A thin, end-to-end RAG slice: given a ticker or question, retrieve relevant
source excerpts and generate a structured, **cited** research note.

Phase 0 runs **fully offline** with deterministic "fake" providers — no API key,
no database, no network — so the entire pipeline is testable before you spend a
cent. Flipping one env var swaps in real models.

## What works right now

- `POST /research` → a structured markdown report with sections: Executive
  Summary, Business Overview, Key Opportunities, Key Risks, Recent News Context,
  Market Snapshot, Bull Case, Bear Case, Sources.
- Retrieval over chunked source documents with cosine similarity.
- Inline `[S#]` citations that map to actually-retrieved sources.
- A test suite that runs offline and checks retrieval relevance + citation
  integrity.

## Architecture (Phase 0)

```
data_sources  ->  chunking  ->  embedder  ->  vector store
                                                   |
question ---------------------> embedder -----> retrieve top-k
                                                   |
                                         report.build_prompt
                                                   |
                                                  LLM  -> structured report
```

Every stage sits behind an interface (`app/providers/`), so later phases are
*additive*, not rewrites:

| Seam | Phase 0 | Later |
| --- | --- | --- |
| `data_sources.py` | local markdown | PDF parsing + news/market API (Phase 2) |
| `chunking.py` | fixed-size chars | structure-aware, token-based (Phase 1) |
| `providers/embeddings.py` | hashing vectorizer | real embedding model |
| `providers/vectorstore.py` | in-memory cosine | pgvector + hybrid search (Phase 1) |
| `providers/llm.py` | templated fake | real LLM |
| — | — | planner/agent + tools (Phase 2) |
| — | citation integrity test | full eval harness: recall@k, faithfulness (Phase 1) |

## Run it

### Offline (fake mode — no setup, no keys)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# run the tests (fully offline)
pytest -q
# or without pytest:
python -m tests.test_pipeline

# run the API
uvicorn app.main:app --reload
# open http://localhost:8000/docs and POST /research
```

Example request body:

```json
{ "question": "What are the key risks and opportunities for AAPL?" }
```

### Real mode (OpenAI)

```bash
cp .env.example .env
# set PROVIDER_MODE=openai and OPENAI_API_KEY=... in .env
export $(grep -v '^#' .env | xargs)
uvicorn app.main:app --reload
```

Nothing else changes — only the provider implementations swap.

> This is research tooling, not financial advice.

## Layout

```
app/
  config.py              # settings + PROVIDER_MODE switch
  types.py               # domain dataclasses (no framework deps)
  chunking.py            # fixed-size chunking
  data_sources.py        # load documents (Phase 0: local markdown)
  report.py              # report sections + prompt builder
  pipeline.py            # ingest() + research() orchestration
  schemas.py             # pydantic API models
  main.py                # FastAPI app
  providers/
    __init__.py          # factory: picks fake vs real from config
    embeddings.py        # Embedder + FakeEmbedder + OpenAIEmbedder
    vectorstore.py       # VectorStore + InMemoryVectorStore (+ pgvector TODO)
    llm.py               # LLM + FakeLLM + OpenAILLM
data/
  AAPL_sample.md         # synthetic source material for testing
tests/
  test_pipeline.py       # offline end-to-end tests
```

## Next: Phase 1

1. Build a small labeled eval set (question → which chunk(s) are relevant).
2. Measure baseline recall@k + MRR on the current naive retrieval.
3. Add a `PgVectorStore` + hybrid (keyword + vector) search behind the existing
   `VectorStore` interface; re-measure the lift.
4. Add a faithfulness check (every claim supported by a retrieved chunk) — the
   `test_every_citation_maps_to_a_retrieved_source` test is its seed.
```
