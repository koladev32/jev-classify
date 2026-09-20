"""Backpressured, rate-limited, resumable batched Jev pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any

try:
    from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy
except ImportError as error:  # pragma: no cover - exercised by CLI environments
    raise SystemExit(
        "Install dependencies first: python3 -m pip install typesafe-sdk"
    ) from error

from ..constants import JEV_MODEL
from ..datasets import load_records, select_records
from ..metrics import counts
from ..models import Record
from ..providers.jev import classify_batch
from ..reporting import summarize_batch_run
from ..resilience import RequestRateLimiter
from ..storage import append_jsonl, read_jsonl


async def run(args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set. Source ~/.zshrc before running.")
    if args.batch_size < 1 or args.requests_per_second <= 0 or args.concurrency < 1:
        raise SystemExit(
            "batch-size, requests-per-second, and concurrency must be positive."
        )

    records = select_records(load_records(args.data_root), args.limit, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    batches_path = args.output_dir / "batches.jsonl"
    summary_path = args.output_dir / "summary.json"
    batches = [
        records[start : start + args.batch_size]
        for start in range(0, len(records), args.batch_size)
    ]

    existing_batch_summaries = {
        summary["batch_index"]: summary
        for summary in read_jsonl(batches_path)
        if "batch_index" in summary
    }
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
    queue: asyncio.Queue[tuple[int, list[Record]] | None] = asyncio.Queue(
        maxsize=queue_size
    )
    batch_summaries: dict[int, dict[str, Any]] = {}
    write_lock = asyncio.Lock()
    results_stream = results_path.open("a", encoding="utf-8")
    batches_stream = batches_path.open("a", encoding="utf-8")
    client = AsyncTypeSafeClient(
        api_key=api_key,
        model=JEV_MODEL,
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
                    append_jsonl(batches_stream, [batch_summary])
                    append_jsonl(results_stream, results_for_batch)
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
    ordered_batch_summaries = [
        all_batch_summaries[index] for index in range(len(batches))
    ]
    latest_results = {
        f"{result['source']}:{result['record_id']}": result
        for result in read_jsonl(results_path)
        if "source" in result and "record_id" in result
    }
    results = [latest_results[f"{record.source}:{record.record_id}"] for record in records]
    summary = summarize_batch_run(results, ordered_batch_summaries, elapsed_ms, args)
    summary["requested_records"] = len(records)
    summary["resumed_batches"] = len(completed_batch_indexes)
    summary["pending_batches"] = len(pending_batches)
    summary["selected_sources"] = counts(
        [{"source": record.source} for record in records], "source"
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary
