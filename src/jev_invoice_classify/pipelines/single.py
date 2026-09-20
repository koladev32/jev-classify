"""One-document-per-request Jev pipeline with resumable checkpoints."""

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
from ..providers.jev import classify_one
from ..reporting import summarize_single_run
from ..storage import append_jsonl, read_jsonl


async def run(args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.environ.get("TYPESAFE_API_KEY")
    if not api_key:
        raise SystemExit("TYPESAFE_API_KEY is not set. Source ~/.zshrc before running.")

    records = select_records(load_records(args.data_root), args.limit, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "results.jsonl"
    summary_path = args.output_dir / "summary.json"
    completed = {
        f"{result['source']}:{result['record_id']}": result
        for result in read_jsonl(results_path)
        if "source" in result and "record_id" in result
    }
    pending = [
        record
        for record in records
        if f"{record.source}:{record.record_id}" not in completed
    ]

    run_started = time.perf_counter()
    semaphore = asyncio.Semaphore(args.concurrency)
    client = AsyncTypeSafeClient(
        api_key=api_key,
        model=JEV_MODEL,
        timeout=args.timeout,
        retry=RetryPolicy(max_retries=0),
    )
    write_lock = asyncio.Lock()
    try:
        with results_path.open("a", encoding="utf-8") as stream:

            async def process(record: Any) -> None:
                result = await classify_one(client, record, semaphore, args)
                async with write_lock:
                    append_jsonl(stream, [result])
                    completed[f"{record.source}:{record.record_id}"] = result

            await asyncio.gather(*(process(record) for record in pending))
    finally:
        await client.aclose()

    results = [completed[f"{record.source}:{record.record_id}"] for record in records]
    summary = summarize_single_run(
        results, (time.perf_counter() - run_started) * 1000, args
    )
    summary["requested_records"] = len(records)
    summary["resumed_records"] = len(records) - len(pending)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary
