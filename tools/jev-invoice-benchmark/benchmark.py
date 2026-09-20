#!/usr/bin/env python3
"""Measure Jev document routing over the local invoice datasets."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import pyarrow.parquet as parquet
    from typesafe_sdk import AsyncTypeSafeClient, Choice
except ImportError as error:  # pragma: no cover - exercised by the CLI environment
    raise SystemExit(
        "Install dependencies first: python3 -m pip install pyarrow typesafe-sdk"
    ) from error


MODEL = "jev-latest"
ROUTE_NAMES = {
    "invoice": "Ledger Agent",
    "receipt": "Proof Agent",
    "credit_note": "Offset Agent",
    "debit_note": "Delta Agent",
    "unknown": "Watchtower Agent",
}
DOCUMENT_CRITERIA = {
    "invoice": "A request for payment for goods or services, including tax or commercial invoices.",
    "receipt": "Proof that a purchase or payment occurred, typically issued at point of sale.",
    "credit_note": "A document reducing, reversing, or correcting a prior invoice.",
    "debit_note": "A document increasing or adding to an amount owed.",
    "unknown": "The document type cannot be determined reliably from the text.",
}


@dataclass(frozen=True)
class Record:
    source: str
    record_id: str
    gold_type: str | None
    text: str

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def read_winuim(path: Path) -> list[Record]:
    records: list[Record] = []
    rows = parquet.read_table(path, columns=["text"], use_threads=False).to_pylist()
    for index, row in enumerate(rows):
        raw = row["text"] or ""
        user_text = raw.split("<|im_start|>user\n", 1)[1].split(
            "<|im_end|>", 1
        )[0]
        answer = raw.split("<|im_start|>assistant\n", 1)[1].split(
            "<|im_end|>", 1
        )[0]
        gold_type = json.loads(answer).get("doc_type")
        text = user_text.split("\n\n", 1)[-1]
        records.append(Record("Winuim", str(index), gold_type, text))
    return records


def read_amaye15(directory: Path) -> list[Record]:
    records: list[Record] = []
    for path in sorted(directory.glob("*.parquet")):
        table = parquet.read_table(path, columns=["ocr", "label"], use_threads=False)
        for index, row in enumerate(table.to_pylist()):
            blocks = row["ocr"] or []
            text = "\n".join(
                block.get("text", "")
                for block in blocks
                if isinstance(block, dict) and block.get("text")
            )
            gold_type = "invoice" if row["label"] == 1 else "unknown"
            records.append(Record("amaye15", f"{path.name}:{index}", gold_type, text))
    return records


def read_fatura2(directory: Path) -> list[Record]:
    records: list[Record] = []
    for path in sorted(directory.glob("*.parquet")):
        table = parquet.read_table(path, columns=["tokens", "id"], use_threads=False)
        for row in table.to_pylist():
            records.append(
                Record("FATURA2", f"{path.name}:id={row['id']}", "invoice", " ".join(row["tokens"] or []))
            )
    return records


def load_records(data_root: Path) -> list[Record]:
    records = read_winuim(data_root / "winuim" / "train.parquet")
    records.extend(read_amaye15(data_root / "amaye15-invoices-google-ocr"))
    records.extend(read_fatura2(data_root / "fatura2"))
    return records


def select_records(records: list[Record], limit: int | None, seed: int) -> list[Record]:
    if limit is None or limit >= len(records):
        return records
    if limit < 3:
        raise ValueError("--limit must be at least 3 when sampling all sources")
    grouped: dict[str, list[Record]] = {}
    for record in records:
        grouped.setdefault(record.source, []).append(record)
    rng = random.Random(seed)
    sources = sorted(grouped)
    selected: list[Record] = []
    for position, source in enumerate(sources):
        quota = limit // len(sources) + (1 if position < limit % len(sources) else 0)
        selected.extend(rng.sample(grouped[source], quota))
    rng.shuffle(selected)
    return selected


def question() -> Choice:
    return Choice(
        instructions=(
            "Classify the document into exactly one document type for routing. "
            "Use the document content only. Do not infer a type from dataset names or metadata."
        ),
        criteria=DOCUMENT_CRITERIA,
    )


def usage_values(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    return getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)


def route_for(choice: str, confidence: float, threshold: float | None) -> str:
    if threshold is not None and confidence < threshold:
        return ROUTE_NAMES["unknown"]
    return ROUTE_NAMES.get(choice, ROUTE_NAMES["unknown"])


async def classify(
    client: AsyncTypeSafeClient,
    record: Record,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
) -> dict[str, Any]:
    async with semaphore:
        started_at = now_iso()
        started = time.perf_counter()
        attempts = 0
        last_error: str | None = None
        for attempts in range(1, args.max_retries + 2):
            try:
                response = await client.system_one(
                    state={"document_text": record.text},
                    questions={"document_type": question()},
                    model=MODEL,
                    timeout=args.timeout,
                )
                answer = response.answers["document_type"]
                confidence = float(answer.confidence)
                input_tokens, output_tokens = usage_values(response)
                return {
                    "started_at": started_at,
                    "finished_at": now_iso(),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "attempts": attempts,
                    "source": record.source,
                    "record_id": record.record_id,
                    "text_hash": record.text_hash,
                    "char_count": len(record.text),
                    "word_count": len(record.text.split()),
                    "gold_type": record.gold_type,
                    "predicted_type": answer.choice,
                    "confidence": confidence,
                    "route": route_for(answer.choice, confidence, args.review_threshold),
                    "probabilities": {
                        key: round(float(value), 6)
                        for key, value in answer.probabilities.items()
                    },
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "error": None,
                }
            except Exception as error:  # noqa: BLE001 - benchmark must log and continue
                last_error = f"{type(error).__name__}: {error}"
                if attempts <= args.max_retries:
                    await asyncio.sleep(args.retry_backoff * (2 ** (attempts - 1)))
        return {
            "started_at": started_at,
            "finished_at": now_iso(),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "attempts": attempts,
            "source": record.source,
            "record_id": record.record_id,
            "text_hash": record.text_hash,
            "char_count": len(record.text),
            "word_count": len(record.text.split()),
            "gold_type": record.gold_type,
            "predicted_type": None,
            "confidence": None,
            "route": ROUTE_NAMES["unknown"],
            "probabilities": {},
            "input_tokens": None,
            "output_tokens": None,
            "error": last_error,
        }


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return round(values[lower] + (values[upper] - values[lower]) * (position - lower), 2)


def summarize(results: list[dict[str, Any]], elapsed_ms: float, args: argparse.Namespace) -> dict[str, Any]:
    successful = [result for result in results if result["error"] is None]
    latencies = [result["latency_ms"] for result in successful]
    input_tokens = [result["input_tokens"] for result in results if result["input_tokens"] is not None]
    output_tokens = [result["output_tokens"] for result in results if result["output_tokens"] is not None]
    correct = [result for result in successful if result["predicted_type"] == result["gold_type"]]
    summary: dict[str, Any] = {
        "created_at": now_iso(),
        "model": MODEL,
        "records": len(results),
        "successful": len(successful),
        "errors": len(results) - len(successful),
        "exact_type_accuracy": round(len(correct) / len(successful), 6) if successful else None,
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput_per_second": round(len(results) / (elapsed_ms / 1000), 4) if elapsed_ms else None,
        "latency_ms": {
            "min": round(min(latencies), 2) if latencies else None,
            "mean": round(statistics.mean(latencies), 2) if latencies else None,
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
            "max": round(max(latencies), 2) if latencies else None,
        },
        "input_tokens": sum(input_tokens) if input_tokens else None,
        "output_tokens": sum(output_tokens) if output_tokens else None,
        "retry_attempts_total": sum(max(0, result["attempts"] - 1) for result in results),
        "confidence_mean": round(
            statistics.mean(result["confidence"] for result in successful), 6
        )
        if successful
        else None,
        "predicted_types": _counts(results, "predicted_type"),
        "routes": _counts(results, "route"),
        "sources": _source_summary(results),
        "config": {
            "concurrency": args.concurrency,
            "timeout_seconds": args.timeout,
            "max_retries": args.max_retries,
            "review_threshold": args.review_threshold,
        },
    }
    return summary


def _counts(results: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        value = result[key] or "error"
        counts[value] = counts.get(value, 0) + 1
    return counts


def _source_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for source in sorted({result["source"] for result in results}):
        source_results = [result for result in results if result["source"] == source]
        successful = [result for result in source_results if result["error"] is None]
        summary[source] = {
            "records": len(source_results),
            "errors": len(source_results) - len(successful),
            "exact_type_accuracy": round(
                sum(result["predicted_type"] == result["gold_type"] for result in successful)
                / len(successful),
                6,
            )
            if successful
            else None,
            "mean_latency_ms": round(
                statistics.mean(result["latency_ms"] for result in successful), 2
            )
            if successful
            else None,
        }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-backoff", type=float, default=1.0)
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=None,
        help="Optional confidence threshold below which documents go to Watchtower Agent.",
    )
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set. Source ~/.zshrc before running.")
    records = select_records(load_records(args.data_root), args.limit, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    summary_path = args.output_dir / "summary.json"
    completed: dict[str, dict[str, Any]] = {}
    if results_path.exists():
        with results_path.open(encoding="utf-8") as stream:
            for line in stream:
                result = json.loads(line)
                completed[f"{result['source']}:{result['record_id']}"] = result
    pending = [
        record
        for record in records
        if f"{record.source}:{record.record_id}" not in completed
    ]
    run_started = time.perf_counter()
    semaphore = asyncio.Semaphore(args.concurrency)
    from typesafe_sdk import RetryPolicy

    client = AsyncTypeSafeClient(
        api_key=api_key,
        model=MODEL,
        timeout=args.timeout,
        retry=RetryPolicy(max_retries=0),
    )
    write_lock = asyncio.Lock()
    try:
        with results_path.open("a", encoding="utf-8") as stream:
            async def one(record: Record) -> None:
                result = await classify(client, record, semaphore, args)
                async with write_lock:
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    completed[f"{record.source}:{record.record_id}"] = result

            await asyncio.gather(*(one(record) for record in pending))
    finally:
        await client.aclose()
    results = [completed[f"{record.source}:{record.record_id}"] for record in records]
    summary = summarize(results, (time.perf_counter() - run_started) * 1000, args)
    summary["requested_records"] = len(records)
    summary["resumed_records"] = len(records) - len(pending)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        asyncio.run(run(parse_args()))
    except KeyboardInterrupt:
        sys.exit("Interrupted; rerun with the same --output-dir to resume.")
