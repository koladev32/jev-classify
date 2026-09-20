"""CLI for the comparative OpenAI pilot."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from ..pipelines.openai import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure OpenAI document routing over a small invoice sample."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-backoff", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    asyncio.run(run(parse_args()))


if __name__ == "__main__":
    main()
