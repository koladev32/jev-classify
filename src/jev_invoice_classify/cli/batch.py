"""CLI for the backpressured batched Jev benchmark."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from ..pipelines.batch import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure batched Jev routing over local invoice datasets."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--requests-per-second", type=float, default=15.0)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--queue-size", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-backoff", type=float, default=0.5)
    parser.add_argument("--max-retry-delay", type=float, default=30.0)
    parser.add_argument("--review-threshold", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    try:
        asyncio.run(run(parse_args()))
    except KeyboardInterrupt:
        sys.exit("Interrupted; rerun with the same command to repeat the measurement.")


if __name__ == "__main__":
    main()
