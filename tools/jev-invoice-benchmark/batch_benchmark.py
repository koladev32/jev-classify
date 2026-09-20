#!/usr/bin/env python3
"""Measure batched Jev document routing over the local invoice datasets."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from benchmark import (
    DOCUMENT_CRITERIA,
    MODEL,
    ROUTE_NAMES,
    Record,
    load_records,
    now_iso,
    route_for,
    select_records,
)

try:
    from typesafe_sdk import AsyncTypeSafeClient, Choice, RetryPolicy
except ImportError as error:  # pragma: no cover - exercised by the CLI environment
    raise SystemExit(
        "Install dependencies first: python3 -m pip install pyarrow typesafe-sdk"
    ) from error


INPUT_COST_PER_MILLION = 0.042
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}


class RequestRateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1 / requests_per_second
        self.next_slot = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self.lock:
            now = time.monotonic()
            scheduled = max(now, self.next_slot)
            self.next_slot = scheduled + self.interval
        delay = scheduled - now
        if delay > 0:
            await asyncio.sleep(delay)


def error_status(error: BaseException) -> int | None:
    value = getattr(error, "status", None) or getattr(error, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def retry_after_seconds(error: BaseException) -> float | None:
    retry_after_ms = getattr(error, "retry_after_ms", None)
    if retry_after_ms is not None:
        return max(0.0, float(retry_after_ms) / 1_000)
    headers = getattr(error, "headers", None) or {}
    for name in ("retry-after-ms", "Retry-After", "retry-after"):
        value = headers.get(name) if hasattr(headers, "get") else None
        if value is not None:
            try:
                parsed = float(value)
                return parsed / 1_000 if "ms" in name.lower() else parsed
            except (TypeError, ValueError):
                return None
    return None


def is_retryable(error: BaseException) -> bool:
    status = error_status(error)
    if status is not None:
        return status in RETRYABLE_STATUS_CODES
    name = type(error).__name__.lower()
    return any(token in name for token in ("connection", "timeout", "ratelimit", "internalserver"))


def batch_question(key: str) -> Choice:
    return Choice(
        instructions=(
            f"Classify the invoice document at `documents.{key}` into exactly one "
            "document type for routing. Use the document content only. Do not infer "
            "a type from dataset names or metadata."
        ),
        criteria=DOCUMENT_CRITERIA,
    )


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower), 2)


def batch_key(index: int, record: Record) -> str:
    return f"doc_{index}_{record.text_hash}"


def error_result(record: Record, batch_index: int, error: str, attempts: int) -> dict[str, Any]:
    return {
        "batch_index": batch_index,
        "source": record.source,
        "record_id": record.record_id,
        "text_hash": record.text_hash,
        "gold_type": record.gold_type,
        "predicted_type": None,
        "route": ROUTE_NAMES["unknown"],
        "confidence": None,
        "probabilities": {},
        "input_tokens": None,
        "output_tokens": None,
        "batch_latency_ms": None,
        "attempts": attempts,
        "error": error,
    }


async def classify_batch(
    client: AsyncTypeSafeClient,
    batch_index: int,
    records: list[Record],
    limiter: RequestRateLimiter,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    documents = {batch_key(batch_index * args.batch_size + index, record): record for index, record in enumerate(records)}
    state = {"documents": {key: record.text for key, record in documents.items()}}
    questions = {key: batch_question(key) for key in documents}
    started_at = now_iso()
    started = time.perf_counter()
    last_error: str | None = None
    attempts = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    response: Any = None
    retry_events: list[dict[str, Any]] = []
    for attempts in range(1, args.max_retries + 2):
        await limiter.acquire()
        try:
            response = await client.system_one(
                state=state,
                questions=questions,
                model=MODEL,
                timeout=args.timeout,
            )
            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "input_tokens", None) if usage else None
            output_tokens = getattr(usage, "output_tokens", None) if usage else None
            break
        except Exception as error:  # noqa: BLE001 - benchmark must log and continue
            last_error = f"{type(error).__name__}: {error}"
            status = error_status(error)
            retryable = is_retryable(error)
            requested_delay = retry_after_seconds(error)
            delay = requested_delay if requested_delay is not None else args.retry_backoff * (2 ** (attempts - 1))
            delay = min(delay, args.max_retry_delay)
            retry_events.append(
                {
                    "attempt": attempts,
                    "status": status,
                    "retryable": retryable,
                    "delay_seconds": round(delay, 3),
                    "error_type": type(error).__name__,
                }
            )
            if attempts > args.max_retries or not retryable:
                break
            await asyncio.sleep(delay)

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    batch_summary = {
        "batch_index": batch_index,
        "records": len(records),
        "started_at": started_at,
        "finished_at": now_iso(),
        "latency_ms": latency_ms,
        "attempts": attempts,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error": last_error,
        "retry_events": retry_events,
    }
    if response is None:
        return batch_summary, [error_result(record, batch_index, last_error or "unknown error", attempts) for record in records]

    results: list[dict[str, Any]] = []
    for key, record in documents.items():
        try:
            answer = response.answers[key]
            confidence = float(answer.confidence)
            results.append(
                {
                    "batch_index": batch_index,
                    "source": record.source,
                    "record_id": record.record_id,
                    "text_hash": record.text_hash,
                    "gold_type": record.gold_type,
                    "predicted_type": answer.choice,
                    "route": route_for(answer.choice, confidence, args.review_threshold),
                    "confidence": confidence,
                    "probabilities": {name: round(float(value), 6) for name, value in answer.probabilities.items()},
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "batch_latency_ms": latency_ms,
                    "attempts": attempts,
                    "error": None,
                }
            )
        except Exception as error:  # noqa: BLE001 - retain partial batch diagnostics
            results.append(error_result(record, batch_index, f"{type(error).__name__}: {error}", attempts))
    return batch_summary, results


def summarize(
    results: list[dict[str, Any]],
    batches: list[dict[str, Any]],
    elapsed_ms: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    successful = [result for result in results if result["error"] is None]
    latencies = [batch["latency_ms"] for batch in batches if batch["error"] is None]
    input_tokens = [batch["input_tokens"] for batch in batches if batch["input_tokens"] is not None]
    output_tokens = [batch["output_tokens"] for batch in batches if batch["output_tokens"] is not None]
    correct = [result for result in successful if result["predicted_type"] == result["gold_type"]]
    return {
        "created_at": now_iso(),
        "model": MODEL,
        "records": len(results),
        "batch_requests": len(batches),
        "successful_records": len(successful),
        "failed_records": len(results) - len(successful),
        "successful_requests": sum(batch["error"] is None for batch in batches),
        "failed_requests": sum(batch["error"] is not None for batch in batches),
        "exact_type_accuracy": round(len(correct) / len(successful), 6) if successful else None,
        "elapsed_ms": round(elapsed_ms, 2),
        "elapsed_seconds": round(elapsed_ms / 1000, 2),
        "document_throughput_per_second": round(len(results) / (elapsed_ms / 1000), 4) if elapsed_ms else None,
        "request_throughput_per_second": round(len(batches) / (elapsed_ms / 1000), 4) if elapsed_ms else None,
        "batch_latency_ms": {
            "min": round(min(latencies), 2) if latencies else None,
            "mean": round(statistics.mean(latencies), 2) if latencies else None,
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "max": round(max(latencies), 2) if latencies else None,
        },
        "input_tokens": sum(input_tokens) if input_tokens else None,
        "output_tokens": sum(output_tokens) if output_tokens else None,
        "input_tokens_per_document": round(sum(input_tokens) / len(results), 2) if input_tokens else None,
        "estimated_input_cost_usd": round(sum(input_tokens) / 1_000_000 * INPUT_COST_PER_MILLION, 6) if input_tokens else None,
        "retry_attempts_total": sum(max(0, batch["attempts"] - 1) for batch in batches),
        "mean_confidence": round(statistics.mean(result["confidence"] for result in successful), 6) if successful else None,
        "predicted_types": _counts(results, "predicted_type"),
        "routes": _counts(results, "route"),
        "config": {
            "batch_size": args.batch_size,
            "target_requests_per_second": args.requests_per_second,
            "concurrency": args.concurrency,
            "queue_size": args.queue_size or args.concurrency * 2,
            "timeout_seconds": args.timeout,
            "max_retries": args.max_retries,
            "max_retry_delay_seconds": args.max_retry_delay,
            "review_threshold": args.review_threshold,
        },
    }


def _counts(results: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        value = result[key] or "error"
        counts[value] = counts.get(value, 0) + 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--requests-per-second", type=float, default=15.0)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--queue-size", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-backoff", type=float, default=0.5)
    parser.add_argument("--max-retry-delay", type=float, default=30.0)
    parser.add_argument("--review-threshold", type=float, default=None)
    return parser.parse_args()


async def run(args: argparse.Namespace) -> None:
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set. Source ~/.zshrc before running.")
    if args.batch_size < 1 or args.requests_per_second <= 0 or args.concurrency < 1:
        raise SystemExit("batch-size, requests-per-second, and concurrency must be positive.")

    records = select_records(load_records(args.data_root), args.limit, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    batches_path = args.output_dir / "batches.jsonl"
    summary_path = args.output_dir / "summary.json"
    batches = [records[start : start + args.batch_size] for start in range(0, len(records), args.batch_size)]
    existing_batch_summaries: dict[int, dict[str, Any]] = {}
    if batches_path.exists():
        with batches_path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    summary = json.loads(line)
                    existing_batch_summaries[summary["batch_index"]] = summary
                except (json.JSONDecodeError, KeyError):
                    continue
    completed_batch_indexes = {
        index
        for index, summary in existing_batch_summaries.items()
        if 0 <= index < len(batches)
        and summary.get("error") is None
        and summary.get("records") == len(batches[index])
    }
    pending_batches = [
        (index, batch)
        for index, batch in enumerate(batches)
        if index not in completed_batch_indexes
    ]
    limiter = RequestRateLimiter(args.requests_per_second)
    queue_size = args.queue_size or args.concurrency * 2
    queue: asyncio.Queue[tuple[int, list[Record]] | None] = asyncio.Queue(maxsize=queue_size)
    batch_summaries: dict[int, dict[str, Any]] = {}
    batch_results: dict[int, list[dict[str, Any]]] = {}
    write_lock = asyncio.Lock()
    results_stream = results_path.open("a", encoding="utf-8")
    batches_stream = batches_path.open("a", encoding="utf-8")
    client = AsyncTypeSafeClient(
        api_key=api_key,
        model=MODEL,
        timeout=args.timeout,
        retry=RetryPolicy(max_retries=0),
    )
    async def worker() -> None:
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                batch_index, batch = item
                batch_summary, results_for_batch = await classify_batch(
                    client, batch_index, batch, limiter, args
                )
                async with write_lock:
                    batch_summaries[batch_index] = batch_summary
                    batch_results[batch_index] = results_for_batch
                    batches_stream.write(json.dumps(batch_summary, ensure_ascii=False) + "\n")
                    for result in results_for_batch:
                        results_stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    batches_stream.flush()
                    results_stream.flush()
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
    started = time.perf_counter()
    try:
        for item in pending_batches:
            await queue.put(item)
        await queue.join()
        for _ in workers:
            await queue.put(None)
        await asyncio.gather(*workers)
    finally:
        results_stream.close()
        batches_stream.close()
        await client.aclose()
    elapsed_ms = (time.perf_counter() - started) * 1000
    all_batch_summaries = {**existing_batch_summaries, **batch_summaries}
    ordered_batch_summaries = [all_batch_summaries[index] for index in range(len(batches))]
    latest_results: dict[str, dict[str, Any]] = {}
    with results_path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                result = json.loads(line)
                latest_results[f"{result['source']}:{result['record_id']}"] = result
            except (json.JSONDecodeError, KeyError):
                continue
    results = [latest_results[f"{record.source}:{record.record_id}"] for record in records]
    summary = summarize(results, ordered_batch_summaries, elapsed_ms, args)
    summary["requested_records"] = len(records)
    summary["resumed_batches"] = len(completed_batch_indexes)
    summary["pending_batches"] = len(pending_batches)
    summary["selected_sources"] = _counts([{"source": record.source} for record in records], "source")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        asyncio.run(run(parse_args()))
    except KeyboardInterrupt:
        sys.exit("Interrupted; rerun with the same command to repeat the measurement.")
