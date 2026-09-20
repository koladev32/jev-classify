"""Comparative OpenAI pilot pipeline."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from typing import Any

try:
    from openai import AsyncOpenAI
except ImportError as error:  # pragma: no cover - exercised by CLI environments
    raise SystemExit("Install dependencies first: python3 -m pip install openai") from error

from ..datasets import load_records, select_records
from ..metrics import counts
from ..providers.openai import (
    OPENAI_INPUT_PRICE_PER_MILLION,
    OPENAI_MODEL,
    OPENAI_OUTPUT_PRICE_PER_MILLION,
    classify_one,
)
from ..reporting import summarize_openai_run


async def run(args: argparse.Namespace) -> dict[str, Any]:
    api_key = os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "OPENAI_KEY or OPENAI_API_KEY is not set. Source ~/.zshrc first."
        )
    if args.concurrency < 1:
        raise SystemExit("concurrency must be positive")

    records = select_records(load_records(args.data_root), args.limit, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    semaphore = asyncio.Semaphore(args.concurrency)
    async with AsyncOpenAI(
        api_key=api_key, timeout=args.timeout, max_retries=0
    ) as client:
        results = await asyncio.gather(
            *(classify_one(client, record, semaphore, args) for record in records)
        )
    elapsed_ms = (time.perf_counter() - started) * 1000

    results_path = args.output_dir / "results.jsonl"
    summary_path = args.output_dir / "summary.json"
    results_path.write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results),
        encoding="utf-8",
    )
    summary = summarize_openai_run(
        results,
        elapsed_ms,
        args,
        model=OPENAI_MODEL,
        input_price_per_million=OPENAI_INPUT_PRICE_PER_MILLION,
        output_price_per_million=OPENAI_OUTPUT_PRICE_PER_MILLION,
    )
    summary["requested_records"] = len(records)
    summary["selected_sources"] = counts(
        [{"source": record.source} for record in records], "source"
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary
