"""Summary contract for one-document-per-request Jev runs."""

from __future__ import annotations

import statistics
from typing import Any

from ..constants import JEV_MODEL
from ..metrics import counts, latency_summary
from ..time import now_iso


def summarize_single_run(
    results: list[dict[str, Any]], elapsed_ms: float, args: Any
) -> dict[str, Any]:
    successful = [result for result in results if result["error"] is None]
    latencies = [result["latency_ms"] for result in successful]
    input_tokens = [
        result["input_tokens"]
        for result in results
        if result["input_tokens"] is not None
    ]
    output_tokens = [
        result["output_tokens"]
        for result in results
        if result["output_tokens"] is not None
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
        "successful": len(successful),
        "errors": len(results) - len(successful),
        "exact_type_accuracy": (
            round(len(correct) / len(successful), 6) if successful else None
        ),
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput_per_second": (
            round(len(results) / (elapsed_ms / 1000), 4) if elapsed_ms else None
        ),
        "latency_ms": latency_summary(latencies, include_p99=True),
        "input_tokens": sum(input_tokens) if input_tokens else None,
        "output_tokens": sum(output_tokens) if output_tokens else None,
        "retry_attempts_total": sum(
            max(0, result["attempts"] - 1) for result in results
        ),
        "confidence_mean": (
            round(
                statistics.mean(result["confidence"] for result in successful), 6
            )
            if successful
            else None
        ),
        "predicted_types": counts(results, "predicted_type"),
        "routes": counts(results, "route"),
        "sources": source_summary(results),
        "config": {
            "concurrency": args.concurrency,
            "timeout_seconds": args.timeout,
            "max_retries": args.max_retries,
            "review_threshold": args.review_threshold,
        },
    }


def source_summary(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for source in sorted({result["source"] for result in results}):
        source_results = [result for result in results if result["source"] == source]
        successful = [result for result in source_results if result["error"] is None]
        summary[source] = {
            "records": len(source_results),
            "errors": len(source_results) - len(successful),
            "exact_type_accuracy": (
                round(
                    sum(
                        result["predicted_type"] == result["gold_type"]
                        for result in successful
                    )
                    / len(successful),
                    6,
                )
                if successful
                else None
            ),
            "mean_latency_ms": (
                round(
                    statistics.mean(result["latency_ms"] for result in successful),
                    2,
                )
                if successful
                else None
            ),
        }
    return summary
