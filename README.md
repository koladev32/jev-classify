# Jev Invoice Classify

High-throughput document classification and specialist-agent routing for invoice and business-document workflows.

This repository contains the backend benchmark and orchestration logic used to evaluate Jev as a first decision layer for reconciliation systems. It accepts text-first documents, classifies them into operational document types, assigns a specialist route, and persists results for downstream processing and audit.

## What this project does

The system is designed for document streams such as:

- invoices
- receipts
- debit notes
- credit notes
- statements and unclassified business documents

The classification result is converted into a stable operational route:

| Document outcome | Specialist route |
|---|---|
| Invoice | Invoice Reconciliation Agent |
| Receipt | Receipt Verification Agent |
| Debit note | Debit Note Agent |
| Credit note | Credit Note Agent |
| Unknown or low-confidence document | Exception Review Agent |

Jev returns a typed judgment with a selected class, confidence, and probability distribution. The runner adds source metadata, latency, token usage, retry information, and a durable route decision.

## Architecture

```mermaid
flowchart LR
    A[Text document stream] --> B[Dataset / ingestion adapter]
    B --> C[Bounded async queue]
    C --> D[Batch worker pool]
    D --> E[Jev classification]
    E --> F{Document type and confidence}
    F -->|Invoice| G[Invoice Reconciliation Agent]
    F -->|Receipt| H[Receipt Verification Agent]
    F -->|Debit note| I[Debit Note Agent]
    F -->|Credit note| J[Credit Note Agent]
    F -->|Unknown / exception| K[Exception Review Agent]
    G --> L[Checkpoint and event log]
    H --> L
    I --> L
    J --> L
    K --> L
    L --> M[Database or downstream workflow]
```

### Runtime behavior

- Documents are grouped into configurable batches.
- A bounded `asyncio.Queue` provides backpressure.
- Worker concurrency is configurable.
- A request-rate limiter protects the account and keeps throughput predictable.
- Transient failures use status-aware exponential backoff.
- Completed batches and document results are appended immediately to JSONL checkpoints.
- Restarting with the same output directory resumes completed batches instead of duplicating successful work.
- Each result contains enough metadata to support audit, cost accounting, and later database ingestion.

## Repository layout

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/jev_invoice_classify/
│   ├── constants.py             # Taxonomy, routes, models, and prices
│   ├── models.py                # Normalized document record
│   ├── routing.py               # Confidence-gated route selection
│   ├── questions.py             # TypeSafe Choice questions sent to Jev
│   ├── metrics.py               # Percentile, count, and latency helpers
│   ├── time.py                  # Timestamps for persisted events
│   ├── datasets/                # Parquet readers and balanced sampling
│   ├── providers/               # Jev and OpenAI request adapters
│   ├── resilience/              # Rate limiting and retry decisions
│   ├── storage/                 # Append-only JSONL checkpoints
│   ├── reporting/               # Metrics, cost, and summary contracts
│   ├── pipelines/               # Single, batch, and comparison workflows
│   └── cli/                     # Command-line entry points
├── tests/                       # Offline regression suite
└── tools/
    └── jev-invoice-benchmark/
        ├── benchmark.py          # Compatible single-run launcher
        ├── batch_benchmark.py    # Compatible batch launcher
        └── openai_benchmark.py   # Compatible comparison launcher
```

The package follows the runtime flow: datasets normalize records, providers make
typed model calls, pipelines coordinate work, resilience controls pressure and
failures, storage persists checkpoints, and reporting derives aggregate results.
The launchers under `tools/` preserve the original command paths.

## Documents used

The benchmark used **39,700 text records** from three invoice and business-document collections:

| Source | Records | Text representation |
|---|---:|---|
| FATURA2 | 10,000 | Tokenized document text from parquet |
| Winuim | 12,871 | Text-first invoice records with structured targets |
| amaye15 | 16,829 | OCR text blocks and document labels in parquet |
| **Total** | **39,700** | **Text-only Jev input** |

The benchmark sends text to Jev. It does not add an OCR stage, OCR latency, or OCR provider charge.

The Winuim collection is available through its [Hugging Face dataset page](https://huggingface.co/datasets/Winuim/invoice-sft-dataset-v3). The local parquet layout expected by the readers is:

```text
datasets/jev-invoices/
├── winuim/train.parquet
├── amaye15-invoices-google-ocr/*.parquet
└── fatura2/{train,test}.parquet
```

Raw documents are kept outside version control. Place them in the layout above before running a benchmark.

## Full benchmark results

The full corpus was processed with Jev using `jev-latest`.

| Metric | Result |
|---|---:|
| Documents | 39,700 |
| Successful documents | 39,700 |
| Errors | 0 |
| Exact document-type accuracy | 96.3829% |
| Mean confidence | 96.7584% |
| Input tokens | 34,128,326 |
| Output tokens | 2,223,656 |
| Elapsed time | 25 minutes 26 seconds |
| Average throughput | 26.0168 documents/second |
| Retry attempts | 5 |
| Jev input cost | **$1.43339** |

### Latency

| Measure | Result |
|---|---:|
| Minimum | 296.72 ms |
| Mean | 383.55 ms |
| p50 | 370.95 ms |
| p95 | 485.18 ms |
| p99 | 585.91 ms |
| Maximum | 2,648.21 ms |

### Route distribution

| Route | Documents | Share |
|---|---:|---:|
| Invoice Reconciliation Agent | 28,163 | 70.94% |
| Receipt Verification Agent | 9,082 | 22.88% |
| Exception Review Agent | 2,086 | 5.25% |
| Credit Note Agent | 355 | 0.89% |
| Debit Note Agent | 14 | 0.04% |

### Source-level results

| Source | Records | Exact accuracy | Mean latency |
|---|---:|---:|---:|
| FATURA2 | 10,000 | 100.00% | 390.24 ms |
| Winuim | 12,871 | 96.89% | 378.20 ms |
| amaye15 | 16,829 | 93.84% | 383.67 ms |

## Batch validation results

A separate 1,000-document run validated batching, backpressure, retries, checkpointing, and concurrent workers.

### Configuration

```text
batch size:             10 documents/request
target request rate:    15 requests/second
worker concurrency:     24
queue capacity:         48 batches
timeout:                60 seconds
maximum retries:        4
maximum retry delay:    30 seconds
```

### Results

| Metric | Result |
|---|---:|
| Documents processed | 1,000 |
| Successful documents | 1,000 |
| Failed documents | 0 |
| Successful requests | 100 |
| Failed requests | 0 |
| Elapsed time | 6.98 seconds |
| Document throughput | 143.35 documents/second |
| Request throughput | 14.335 requests/second |
| Exact accuracy | 95.10% |
| Mean confidence | 94.83% |
| Input tokens | 614,658 |
| Estimated Jev input cost | $0.025816 |
| Retry attempts | 0 |

## Retry and checkpoint behavior

The batch runner retries transient conditions including:

- HTTP 408
- HTTP 429
- HTTP 500
- HTTP 502
- HTTP 503
- HTTP 504
- HTTP 529

Retry behavior uses the provider’s retry-after metadata when available, then falls back to exponential backoff. Authentication and validation errors are not retried.

Each request writes:

- a batch summary to `batches.jsonl`
- one result per document to `results.jsonl`
- an aggregate `summary.json` at the end of the run

The current checkpoint format is append-only JSONL. The same event shape can be written to PostgreSQL, a queue-backed database, or an event store without changing the classification contract.

## Running the benchmark

### Install

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Set the TypeSafe key in the environment:

```bash
export TYPESAFE_API_KEY="..."
```

### Run a 1,000-document validation

```bash
jev-batch-benchmark \
  --data-root datasets/jev-invoices \
  --output-dir datasets/jev-invoices/runs/batch-pilot-1000 \
  --limit 1000 \
  --seed 20260920 \
  --batch-size 10 \
  --requests-per-second 15 \
  --concurrency 24 \
  --queue-size 48 \
  --timeout 60 \
  --max-retries 4 \
  --retry-backoff 0.5 \
  --max-retry-delay 30
```

### Run the complete corpus

Remove `--limit` to process the full available corpus:

```bash
jev-batch-benchmark \
  --data-root datasets/jev-invoices \
  --output-dir datasets/jev-invoices/runs/full-run \
  --batch-size 10 \
  --requests-per-second 15 \
  --concurrency 24 \
  --queue-size 48 \
  --timeout 60 \
  --max-retries 4 \
  --retry-backoff 0.5 \
  --max-retry-delay 30
```

Rerun the same command and output directory to resume from completed batches.

### Single-document runner

`jev-benchmark` sends one document per request. It writes `results.jsonl` and
`summary.json`, and also resumes from an existing output directory:

```bash
jev-benchmark \
  --data-root datasets/jev-invoices \
  --output-dir datasets/jev-invoices/runs/single-pilot \
  --limit 100 \
  --concurrency 5
```

Add `--review-threshold <0-1>` to send documents below that confidence to the
Exception Review Agent.

### Without installing

The original script paths still work from a checkout, without `pip install -e .`:

```bash
python tools/jev-invoice-benchmark/benchmark.py --help
python tools/jev-invoice-benchmark/batch_benchmark.py --help
python tools/jev-invoice-benchmark/openai_benchmark.py --help
```

### Comparative OpenAI pilot

The optional OpenAI runner uses `OPENAI_API_KEY` and sends one document per request:

```bash
export OPENAI_API_KEY="..."
jev-openai-benchmark \
  --data-root datasets/jev-invoices \
  --output-dir datasets/jev-invoices/runs/openai-pilot \
  --limit 10 \
  --concurrency 5
```

Run the offline regression suite with:

```bash
python -m unittest discover -v
```

## Cost model

### Jev measured cost

The full run consumed 34,128,326 input tokens at $0.042 per million input tokens:

```text
34,128,326 / 1,000,000 × $0.042 = $1.43339
```

That is approximately **$0.0000361 per document**.

### One-million-document daily model

Using the measured Jev cost per document:

| Volume | Jev input cost |
|---|---:|
| 1,000 documents | $0.036 |
| 1 million documents/day | $36 |
| 30 million documents/month | $1,083 |
| 365 million documents/year | $13,179 |

One million documents per day requires an average of 11.57 documents/second. At 20 documents/second, the stream completes in approximately 13 hours 53 minutes.

### Illustrative LLM comparison

The following figures use the token profile observed in the Terra pilot and the measured price assumptions. They are **very approximate planning examples**, not vendor quotes.

| Model | Projected 39,700-document run | Projected 1M documents/day | Projected 30-day month |
|---|---:|---:|---:|
| Jev | $1.43 actual | $36 | $1,083 |
| GPT-5.6 Luna | $6.09 | $153 | $4,605 |
| Claude Sonnet 5 | $57.72 | $1,454 | $43,600 |
| GPT-5.6 Terra | $60.93 | $1,535 | $46,000 |
| GPT-5.6 Sol | $115.45 | $2,908 | $87,200 |
| Claude Opus 5 | $144.31 | $3,637 | $109,100 |
| GPT-6 Astra | $288.62 | $7,274 | $218,200 |
| Claude Fable 5.1 | $288.62 | $7,274 | $218,200 |

### Illustrative document-service comparison

Document services bundle different capabilities, so these comparisons are also **very approximate**.

| Service | Public reference | 1M-document daily illustration |
|---|---|---:|
| [Veryfi invoice API](https://www.veryfi.com/pricing/) | Public list price of $0.16/invoice before volume discounts | ~$160,000/day |
| [Rossum](https://rossum.ai/pricing/) | Enterprise pricing is quote-based; its Ultimate tier targets millions of transactions | Custom quote |
| [Nanonets](https://nanonets.com/products/document-intelligence) | Enterprise document intelligence and agent-ready structured output | Custom quote |

Veryfi’s public price includes a document-processing service rather than raw LLM inference, so the comparison includes OCR, extraction, platform, and workflow economics. It is useful for market positioning, not as a like-for-like model price.

## Business workflow

```mermaid
sequenceDiagram
    participant S as Document stream
    participant Q as Bounded queue
    participant J as Jev
    participant R as Route agent
    participant X as Checkpoint store

    S->>Q: Add text document
    Q->>J: Submit bounded batch
    J-->>Q: Typed judgment and probabilities
    Q->>R: Route by type and confidence
    R->>X: Persist result and metrics
    X-->>S: Auditable processing event
```

The result contract is intentionally small and composable:

```json
{
  "source": "Winuim",
  "record_id": "20481",
  "gold_type": "invoice",
  "predicted_type": "invoice",
  "route": "Invoice Reconciliation Agent",
  "confidence": 0.99,
  "batch_latency_ms": 384.2,
  "attempts": 1,
  "error": null
}
```

## Scaling model

At 10 documents per request:

- 1 million documents/day = 100,000 requests/day
- average request rate = 1.16 requests/second
- 20 documents/second = 2 requests/second

At the measured full-run input profile of approximately 860 tokens/document:

- 20 documents/second = approximately 17,200 input tokens/second
- 1 million documents/day = approximately 860 million input tokens/day

The queue and worker settings are configurable so throughput can be increased without changing the classification contract.

## License and data

The source code can be published independently of the source datasets. Dataset redistribution rights should be checked for each collection before committing or hosting raw parquet files. This repository expects data to be supplied locally and keeps raw documents and generated results out of version control.
