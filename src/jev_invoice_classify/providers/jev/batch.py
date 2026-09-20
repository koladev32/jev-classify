"""Batched Jev classification, status-aware retries, and result normalization."""

from __future__ import annotations

import argparse
import asyncio
import time
from typing import Any

try:
    from typesafe_sdk import AsyncTypeSafeClient
except ImportError as error:  # pragma: no cover - exercised by CLI environments
    raise SystemExit(
        "Install dependencies first: python3 -m pip install typesafe-sdk"
    ) from error

from ...constants import JEV_MODEL, ROUTE_NAMES
from ...models import Record
from ...questions import batch_document_type_question
from ...resilience import (
    RequestRateLimiter,
    error_status,
    is_retryable,
    retry_after_seconds,
)
from ...routing import route_for
from ...time import now_iso
from .common import usage_values


def batch_key(index: int, record: Record) -> str:
    return f"doc_{index}_{record.text_hash}"


def batch_error_result(
    record: Record, batch_index: int, error: str, attempts: int
) -> dict[str, Any]:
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
    documents = {
        batch_key(batch_index * args.batch_size + index, record): record
        for index, record in enumerate(records)
    }
    state = {"documents": {key: record.text for key, record in documents.items()}}
    questions = {key: batch_document_type_question(key) for key in documents}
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
                model=JEV_MODEL,
                timeout=args.timeout,
            )
            input_tokens, output_tokens = usage_values(response)
            break
        except Exception as error:  # noqa: BLE001 - benchmark logs and continues
            last_error = f"{type(error).__name__}: {error}"
            status = error_status(error)
            retryable = is_retryable(error)
            requested_delay = retry_after_seconds(error)
            delay = (
                requested_delay
                if requested_delay is not None
                else args.retry_backoff * (2 ** (attempts - 1))
            )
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
        return batch_summary, [
            batch_error_result(
                record, batch_index, last_error or "unknown error", attempts
            )
            for record in records
        ]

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
                    "route": route_for(
                        answer.choice, confidence, args.review_threshold
                    ),
                    "confidence": confidence,
                    "probabilities": {
                        name: round(float(value), 6)
                        for name, value in answer.probabilities.items()
                    },
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "batch_latency_ms": latency_ms,
                    "attempts": attempts,
                    "error": None,
                }
            )
        except Exception as error:  # noqa: BLE001 - retain partial diagnostics
            results.append(
                batch_error_result(
                    record,
                    batch_index,
                    f"{type(error).__name__}: {error}",
                    attempts,
                )
            )
    return batch_summary, results
