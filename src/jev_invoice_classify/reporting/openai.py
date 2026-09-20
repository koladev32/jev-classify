"""Summary contract and cost calculation for comparative OpenAI runs."""

from __future__ import annotations

import statistics
from typing import Any

from ..metrics import counts, latency_summary
from ..time import now_iso


def summarize_openai_run(
    results: list[dict[str, Any]],
    elapsed_ms: float,
    args: Any,
    *,
    model: str,
    input_price_per_million: float,
    output_price_per_million: float,
) -> dict[str, Any]:
    successful = [result for result in results if result["error"] is None]
    latencies = [result["latency_ms"] for result in successful]
    input_tokens = [
        result["input_tokens"]
        for result in successful
        if result["input_tokens"] is not None
    ]
    output_tokens = [
        result["output_tokens"]
        for result in successful
        if result["output_tokens"] is not None
    ]
    correct = [
        result
        for result in successful
        if result["predicted_type"] == result["gold_type"]
    ]
    input_total = sum(input_tokens)
    output_total = sum(output_tokens)
    return {
        "created_at": now_iso(),
        "model": model,
        "records": len(results),
        "successful": len(successful),
        "errors": len(results) - len(successful),
        "exact_type_accuracy": (
            round(len(correct) / len(successful), 6) if successful else None
        ),
        "elapsed_ms": round(elapsed_ms, 2),
        "elapsed_seconds": round(elapsed_ms / 1000, 2),
        "throughput_per_second": (
            round(len(results) / (elapsed_ms / 1000), 4) if elapsed_ms else None
        ),
        "latency_ms": latency_summary(latencies),
        "input_tokens": input_total,
        "output_tokens": output_total,
        "input_tokens_per_document": (
            round(input_total / len(successful), 2) if successful else None
        ),
        "output_tokens_per_document": (
            round(output_total / len(successful), 2) if successful else None
        ),
        "estimated_cost_usd": round(
            input_total / 1_000_000 * input_price_per_million
            + output_total / 1_000_000 * output_price_per_million,
            6,
        ),
        "retry_attempts_total": sum(
            max(0, result["attempts"] - 1) for result in results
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
            "concurrency": args.concurrency,
            "timeout_seconds": args.timeout,
            "max_retries": args.max_retries,
            "reasoning_effort": "none",
            "structured_output": True,
        },
    }
