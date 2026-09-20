"""One-document Jev classification and result normalization."""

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
from ...questions import document_type_question
from ...routing import route_for
from ...time import now_iso
from .common import usage_values


async def classify_one(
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
                    questions={"document_type": document_type_question()},
                    model=JEV_MODEL,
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
                    "route": route_for(
                        answer.choice, confidence, args.review_threshold
                    ),
                    "probabilities": {
                        key: round(float(value), 6)
                        for key, value in answer.probabilities.items()
                    },
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "error": None,
                }
            except Exception as error:  # noqa: BLE001 - benchmark logs and continues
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
