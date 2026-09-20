"""Provider-independent aggregation helpers."""

from __future__ import annotations

import statistics
from typing import Any


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return round(
        ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower),
        2,
    )


def counts(results: list[dict[str, Any]], key: str) -> dict[str, int]:
    output: dict[str, int] = {}
    for result in results:
        value = result[key] or "error"
        output[value] = output.get(value, 0) + 1
    return output


def latency_summary(latencies: list[float], include_p99: bool = False) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "min": round(min(latencies), 2) if latencies else None,
        "mean": round(statistics.mean(latencies), 2) if latencies else None,
        "p50": percentile(latencies, 0.50),
        "p95": percentile(latencies, 0.95),
    }
    if include_p99:
        summary["p99"] = percentile(latencies, 0.99)
    summary["max"] = round(max(latencies), 2) if latencies else None
    return summary
