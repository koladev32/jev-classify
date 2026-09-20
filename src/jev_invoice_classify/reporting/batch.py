"""Summary contract for batched Jev runs."""

from __future__ import annotations

import statistics
from typing import Any

from ..constants import JEV_INPUT_COST_PER_MILLION, JEV_MODEL
from ..metrics import counts, latency_summary
from ..time import now_iso


def summarize_batch_run(
    results: list[dict[str, Any]],
    batches: list[dict[str, Any]],
    elapsed_ms: float,
    args: Any,
) -> dict[str, Any]:
    successful = [result for result in results if result["error"] is None]
    latencies = [batch["latency_ms"] for batch in batches if batch["error"] is None]
    input_tokens = [
        batch["input_tokens"]
        for batch in batches
        if batch["input_tokens"] is not None
    ]
    output_tokens = [
        batch["output_tokens"]
        for batch in batches
        if batch["output_tokens"] is not None
    ]
    correct = [
        result
        for result in successful
        if result["predicted_type"] == result["gold_type"]
    ]
    return {
        "created_at": now_iso(),
        "model": JEV_MODEL,
        "records": len(results),
        "batch_requests": len(batches),
        "successful_records": len(successful),
        "failed_records": len(results) - len(successful),
        "successful_requests": sum(batch["error"] is None for batch in batches),
        "failed_requests": sum(batch["error"] is not None for batch in batches),
        "exact_type_accuracy": (
            round(len(correct) / len(successful), 6) if successful else None
        ),
        "elapsed_ms": round(elapsed_ms, 2),
        "elapsed_seconds": round(elapsed_ms / 1000, 2),
        "document_throughput_per_second": (
            round(len(results) / (elapsed_ms / 1000), 4) if elapsed_ms else None
        ),
        "request_throughput_per_second": (
            round(len(batches) / (elapsed_ms / 1000), 4) if elapsed_ms else None
        ),
        "batch_latency_ms": latency_summary(latencies),
        "input_tokens": sum(input_tokens) if input_tokens else None,
        "output_tokens": sum(output_tokens) if output_tokens else None,
        "input_tokens_per_document": (
            round(sum(input_tokens) / len(results), 2) if input_tokens else None
        ),
        "estimated_input_cost_usd": (
            round(
                sum(input_tokens) / 1_000_000 * JEV_INPUT_COST_PER_MILLION,
                6,
            )
            if input_tokens
            else None
        ),
        "retry_attempts_total": sum(
            max(0, batch["attempts"] - 1) for batch in batches
        ),
        "mean_confidence": (
            round(
                statistics.mean(result["confidence"] for result in successful), 6
            )
            if successful
            else None
        ),
        "predicted_types": counts(results, "predicted_type"),
        "routes": counts(results, "route"),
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
