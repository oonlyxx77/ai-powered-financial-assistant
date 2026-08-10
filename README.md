# Financial Research Assistant

An **agentic RAG** system for equity research. Given a ticker, a question, or an
uploaded PDF, it resolves the company, gathers real data (SEC filings, news,
market), runs retrieval over the text while injecting structured market data,
and a **planner** drafts a structured, **cited** research note — then a runtime
**faithfulness gate** scores how well every claim is grounded in its sources,
and the system **degrades gracefully** when a data source is unavailable.

Report sections: Executive Summary, Business Overview, Key Opportunities, Key
Risks, Recent News Context, Market Snapshot, Bull Case, Bear Case, Sources.

![alt text](image.png)

**Read-only research only** — the system never executes trades.

Built in phases, all done, **77 tests passing offline**, and **deployed live on
AWS** (ECS Express / Fargate) in real mode.

- **Phase 0** — end-to-end RAG slice with `[S#]` citations, fully offline via
  deterministic fake providers.
- **Phase 1** — retrieval eval harness (golden set + Hit@k/Recall@k/MRR/nDCG),
  four retrieval strategies (dense, BM25, hybrid/RRF, rerank), a real local
  embedder swap, and a faithfulness evaluator.
- **Phase 2** — a per-tool layer (filings/news/market, fake+real), the
  `ResearchPlanner` (orchestration, market-as-citable-source, runtime
  faithfulness gate, graceful degradation), ticker resolution with typo
  tolerance, PDF upload, and **real tools** (SEC EDGAR filings; Finnhub news +
  market).
- **Phase 3** — streaming ingestion (Kafka bus + producer/consumer + live news
  index), production hygiene (per-report cost + p50/p95 latency + caching),
  OpenTelemetry tracing, a single-file UI, and a containerized AWS deployment.

## The one idea that runs through everything

**Every external dependency sits behind an interface with a FAKE (offline,
deterministic) and a REAL implementation** — embedder, LLM, vector store, each
tool, the message bus, the faithfulness judge, and the tracer. The whole system
runs and is tested with no keys and no network; swapping fake → real is one
class each, chosen by config. That's why 77 tests pass in a sandbox with no
internet, and why "add real data" never meant a rewrite.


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

## Phase 1 — retrieval evaluation (current)

**Goal:** make retrieval measurably better and prove it with numbers.
**Deliverable:** an eval harness that scores retrieval strategies on a labeled
question set and prints a comparison table.

### Run the eval

```bash
python -m eval.run          # comparison table across strategies
python -m eval.run --k 3    # change the metric cutoff
python -m tests.test_eval   # metric-correctness + harness sanity tests
```

### What's here

- A multi-company corpus (AAPL, MSFT, NVDA, JPM) so retrieval can actually fail
  and metrics are meaningful (with ~6 chunks every metric is ~1.0 and useless).
- A `Retriever` abstraction (`app/retrieval.py`) with four swappable strategies:
  `dense`, `keyword` (BM25), `hybrid` (reciprocal rank fusion), `hybrid_rerank`.
- A golden set (`eval/dataset.json`) — questions labeled with the source
  section(s) that should be retrieved (source-level relevance).
- Metrics (`eval/metrics.py`): Hit@k, Recall@k, MRR, nDCG@k, all unit-tested.
- Pick the strategy the API uses via `RETRIEVAL_STRATEGY` (default `hybrid`).

### Important: the numbers depend on a REAL embedder

The offline harness uses the fake (lexical) embedder, so `dense` is weak and
`keyword` looks strong — that's an artifact of the fake, not a general truth.
The interesting lift (dense and hybrid pulling ahead) appears when you swap in a
real embedding model. Because retrieval is behind the interface, that's a
one-line provider change, and the SAME harness re-scores everything.

### Remaining Phase 1 steps

1. Swap in a real embedder (OpenAI or a local sentence-transformers model) and
   re-run the harness — this is where dense/hybrid should overtake keyword. DONE
   (see `EMBEDDING_PROVIDER=local` and `python -m eval.run --embedder local`).
4. Generation-side **faithfulness** eval — DONE (see below).

Still open (defensible to defer to Phase 1.5):
2. Add a `PgVectorStore` (Postgres + pgvector) behind the `VectorStore`
   interface; confirm metrics hold, then add SQL-side hybrid search.
3. Replace `LexicalReranker` with a real cross-encoder reranker.

## Faithfulness eval (generation side)

Retrieval eval asks "did we fetch the right chunks?". Faithfulness asks the
other half: "does the report only say things its cited sources support?"

```bash
python -m eval.faithfulness              # lexical judge, offline
python -m eval.faithfulness --judge llm  # real LLM judge (needs PROVIDER_MODE=openai)
python -m tests.test_faithfulness        # includes a hand-crafted UNFAITHFUL report
```

It reports **citation coverage** (are claims cited at all?) and **faithfulness**
(are cited claims actually supported?), and counts **dangling citations**. The
judge is behind an interface: `LexicalJudge` (offline overlap heuristic) or
`LLMJudge` (asks a real model SUPPORTED/UNSUPPORTED). With the fake LLM,
faithfulness is ~1.0 by construction (it copies from cited chunks) — the real
signal comes from running a real LLM with `--judge llm`.

## Phase 2 — tools + planner (in progress)

Goal: replace synthetic docs with real external data fetched by **tools**, with a
**planner** orchestrating and degrading gracefully when a tool fails.

### Checkpoint 1 (done): tool layer

- `app/tools/` — a `Tool` interface with fake + real implementations for
  `filings`, `news`, and `market`, chosen by `TOOLS_PROVIDER` (default `fake`).
- Two kinds of context: news/filings are **text** (-> RAG); the market snapshot
  is **structured data** (-> injected into the prompt directly, not retrieved).
- `gather_context(ticker, tools)` runs all tools, separates text from data, and
  records failures instead of raising — a dead news API yields a missing
  section, not a crash.

```bash
python -m tests.test_tools
```

### Checkpoint 1 remaining / next

- Real ticker extraction + real PDF ingestion (replace the naive regex + local
  markdown loader).
- The **planner**: decompose "research X" into tool-routed subtasks, draft each
  section, synthesize Bull/Bear, run a final faithfulness pass, with retries and
  partial-report fallback.
- Wire the Phase 1 faithfulness eval in as a **runtime gate** before finalizing.
- Implement the real tools (`app/tools/real.py`) against chosen APIs.

Scope guardrail: strictly read-only research. Do not wire trade execution.

### Checkpoint 2 (done): planner + sub-checkpoints

The **planner** (`app/planner.py`) is now the top-level entry point (replacing
the raw pipeline). It orchestrates deterministically:
gather context via tools -> RAG over text + inject market data as a citable
source -> draft -> **faithfulness gate** (Phase 1 eval reused as a runtime guard)
-> return a report that degrades (not crashes) when a tool fails. Each report
carries a quality footer (faithfulness, coverage, unavailable sources).

Sub-checkpoints:
- **Ticker resolution** (`app/ticker.py`): company names resolve to tickers
  ("research Apple" -> AAPL), with $TICKER / all-caps / optional LLM fallback.
- **Upload ingestion** (`app/ingestion.py`): .pdf/.md/.txt uploads flow through
  the same RAG path via `POST /research/upload`.

```bash
python -m tests.test_planner
python -m tests.test_checkpoints
```

Full suite: `pytest -q` (39 tests).

### Phase 2.5 (partial): real tools

- **Filings — IMPLEMENTED** via SEC EDGAR (free, no key). Set
  `FILINGS_PROVIDER=real` and `SEC_USER_AGENT="Your Name your@email.com"`.
  Parsing logic is unit-tested offline (`tests/test_edgar.py`); the live fetch
  runs on your machine (`pip install requests`).
- **News / Market — templates** in `app/tools/real.py`. Each needs a vendor +
  key you choose (these are SEPARATE from your OpenAI key). Fill in one `_fetch`.

Providers are per-tool, so a realistic setup is real filings + fake news/market:
`FILINGS_PROVIDER=real NEWS_PROVIDER=fake MARKET_PROVIDER=fake`.

### Using your OpenAI key (real LLM + embeddings + faithfulness judge)

The OpenAI key powers generation/embeddings, NOT data tools. To run the whole
system with a real model:

```bash
cp .env.example .env          # then set OPENAI_API_KEY, PROVIDER_MODE=openai,
                              # EMBEDDING_PROVIDER=openai
export $(grep -v '^#' .env | xargs)
uvicorn app.main:app --reload
```

Add `FILINGS_PROVIDER=real` to also pull a real 10-K. `.env` is gitignored.

### Real news + market via Finnhub (one key)

`RealNewsTool` and `RealMarketTool` are implemented against Finnhub (free tier,
one key for both). Parsing is unit-tested offline (`tests/test_finnhub.py`).

```bash
# get a free key at finnhub.io, then in .env:
#   FINNHUB_API_KEY=your_key
#   NEWS_PROVIDER=real
#   MARKET_PROVIDER=real
export $(grep -v '^#' .env | xargs)
python -c "
from app.config import Settings
from app.tools.real import RealNewsTool, RealMarketTool
s = Settings()
print('news :', RealNewsTool(s.finnhub_api_key).fetch('AAPL').documents[:1])
print('market:', RealMarketTool(s.finnhub_api_key).fetch('AAPL').market)
"
```

With `FILINGS_PROVIDER=real` too, all three tools are live and Phase 2 is fully
real: real 10-K + real news + real market -> planner -> (real) LLM -> faithfulness gate.

## Phase 3 — production & streaming

### Checkpoint 1 (done): streaming ingestion

Live news flows through a message bus into a persistent index, so retrieval
reflects news that arrived AFTER the app started.

```
NewsProducer --(Document)--> StreamBus --(poll)--> NewsIngestConsumer --> LiveNewsIndex
                              (Kafka /                                     (persistent,
                               in-memory)                                   upsert by id)
                                                                               |
                                        ResearchPlanner reads fresh hits <-----+
```

- `app/streaming/` — `StreamBus` (InMemory fake + Kafka real), `NewsProducer`,
  `NewsIngestConsumer`, `LiveNewsIndex` (idempotent upsert so redelivered
  messages don't duplicate).
- The planner takes an optional `live_index` and merges fresh news into retrieval.

Offline demo (in-memory bus, one process):
```bash
python -m scripts.stream_demo      # watch fresh news become retrievable
python -m tests.test_streaming
```

Real Kafka (two workers + a broker):
```bash
docker compose -f docker-compose.kafka.yml up -d
export STREAM_PROVIDER=kafka KAFKA_BOOTSTRAP_SERVERS=localhost:9092
export NEWS_PROVIDER=real FINNHUB_API_KEY=your_key   # real headlines
python -m scripts.stream_worker producer   # terminal 1: publish news
python -m scripts.stream_worker consumer   # terminal 2: ingest into the index
```

Note: with real Kafka the producer/consumer are separate processes; the
in-memory bus only shares state within ONE process (that's what the demo uses).
For the API to see the live index, the consumer's index must be shared with the
planner process — in production that shared store is pgvector (Phase 3 item 5).

### Checkpoint 2 (done): production hygiene — cost / latency / caching

`app/observability/` adds three composable pieces:
- **Cost** (`cost.py`): a `UsageMeter` records token usage per report and prices
  it via a table; `MeteredEmbedder`/`MeteredLLM` report usage on each real call.
- **Latency** (`latency.py`): a `LatencyTracker` times each planner stage
  (gather / index / retrieve / generate / faithfulness); a `MetricsRegistry`
  accumulates p50/p95 across requests.
- **Caching** (`cache.py`): an LRU `InMemoryCache`; `CachingEmbedder`/`CachingLLM`/
  `CachingTool` skip repeated work.

Composition: `caching( metered( real ) )`, so a cache HIT records no cost and no
latency — proven by `test_cache_hit_records_no_cost`. Every report now carries
`cost_usd`, `tokens`, and per-stage `latency_ms`; `GET /metrics` exposes p50/p95
+ cache stats.

```bash
python -m tests.test_observability      # 13 tests
# demo: run the same ticker twice -> second run hits caches (0 tokens, faster)
```

### Checkpoint 3 (done): minimal UI

`ui/index.html` — a single self-contained page (React via CDN, no build step) that
submits a ticker / question / upload and renders the note with its sources and a
monospace "instrument strip" (faithfulness · cost · latency · sources). Design is
deliberately restrained: warm paper, ink, one teal accent; Fraunces for headings,
Inter for UI, IBM Plex Mono for data.

Run it:
```bash
uvicorn app.main:app --reload            # backend (CORS enabled for local dev)
cd ui && python -m http.server 5173      # serve the UI
# open http://localhost:5173
```
The UI calls the API at http://localhost:8000 (edit the `API` const in index.html
to change). Works in fake mode out of the box; set real providers for live data.

### Tracing (OpenTelemetry, optional)

`app/observability/tracing.py` adds distributed tracing: each research request
becomes a waterfall of spans (gather → index → retrieve → generate →
faithfulness), with cost/tokens/faithfulness attached as span attributes. It's
off by default and NO-OP unless enabled and the otel packages are installed —
the whole app and all tests run without it.

```bash
pip install opentelemetry-api opentelemetry-sdk \
            opentelemetry-instrumentation-fastapi opentelemetry-exporter-otlp

docker compose -f docker-compose.otel.yml up -d      # Jaeger UI at :16686

export TRACING_ENABLED=true OTEL_EXPORTER=otlp \
       OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
uvicorn app.main:app            # NOTE: no --reload (it breaks OTel instrumentation)
```

Make a couple of `/research` calls, then open http://localhost:16686, pick the
`financial-research-assistant` service, and inspect a trace's span timeline.
For a quick look with no backend, set `OTEL_EXPORTER=console` instead.

---

## Deployment & operations (AWS ECS Express / Fargate)

The API is containerized (`Dockerfile`, slim prod deps in `requirements-prod.txt`)
and deployed on **Amazon ECS Express Mode** (Fargate) behind an ALB with HTTPS.
Secrets (OpenAI / Finnhub keys, SEC user-agent) live in **AWS Secrets Manager**
and are injected at runtime; keys are never baked into the image.

- Service: `fra-api-97fb` in cluster `default`, region `us-east-1`
- Image: `<account>.dkr.ecr.us-east-1.amazonaws.com/fra-api:latest`
- Endpoint: the service's `…ecs.us-east-1.on.aws` URL (cert-valid; the raw ALB
  `…elb.amazonaws.com` name will show a cert-hostname warning — use the `on.aws` one)

### Turn the service on / off (Fargate bills while running)

```bash
SVC="--cluster default --service fra-api-97fb --region us-east-1"
aws ecs update-service $SVC --desired-count 1     # ON  (~1–2 min to be ready)
aws ecs update-service $SVC --desired-count 0     # OFF (URL returns 503 until back on)
aws ecs describe-services --cluster default --services fra-api-97fb --region us-east-1 \
  --query "services[0].{running:runningCount,desired:desiredCount}"
```

There's no wake-on-request in plain ECS, so the workflow for a demo is: scale to
1 before showing it, scale to 0 when done.

### Verify it's live

```bash
URL="https://<your-service>.ecs.us-east-1.on.aws"
curl -s "$URL/health" | python3 -m json.tool        # want provider_mode: openai, tools: real
curl -s -X POST "$URL/research" -H "Content-Type: application/json" \
  -d '{"question":"risk for MU"}' | python3 -m json.tool
```
`/docs` (Swagger) is the zero-setup demo. `cost_usd > 0` on a report confirms the
real model actually ran.

### Ship a code change (rebuild → push → redeploy)

```bash
ACCOUNT=<id>; AWS_REGION=us-east-1
REPO=$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com/fra-api
aws ecr get-login-password --region $AWS_REGION \
  | docker login --username AWS --password-stdin $ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com
docker buildx build --platform linux/amd64 -t fra-api .      # amd64 required for Fargate
docker tag fra-api:latest $REPO:latest && docker push $REPO:latest
aws ecs update-service --cluster default --service fra-api-97fb \
  --force-new-deployment --region us-east-1                  # pull the new :latest
```

### The UI against the live API

`ui/index.html` defaults to the live `on.aws` URL. Serve it and open it:
```bash
cd ui && python3 -m http.server 5173      # then open http://localhost:5173
```
Point it at a local backend instead with `?api=http://localhost:8000`. CORS is
controlled by the `CORS_ORIGINS` env var (`*` for dev; set your real origin for
anything public).

### Debugging a failed deploy

```bash
aws ecs describe-services --cluster default --services fra-api-97fb --region us-east-1 \
  --query "services[0].events[0:5].message"                 # plain-English failure reasons
aws logs tail /ecs/fra-api --region us-east-1 --since 15m   # container logs / tracebacks
```
Two deployments stuck with the new one at `running: 0` = the new task is failing
(secrets ARN typo, missing read permission, or a crash) — the events/logs name it.

### Cost guardrails

A **zero-spend budget** alerts on any charge; Cost Anomaly Detection is on by
default. Fargate at `desired-count 1` bills continuously — scale to 0 between
demos. Secrets Manager is ~$0.40/secret/month (SSM Parameter Store is a cheaper
alternative).