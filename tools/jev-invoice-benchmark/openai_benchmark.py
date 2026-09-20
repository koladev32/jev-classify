#!/usr/bin/env python3
"""Backward-compatible entry point for the comparative OpenAI benchmark."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jev_invoice_classify.cli.openai import main, parse_args  # noqa: E402
from jev_invoice_classify.constants import ROUTE_NAMES as ROUTES  # noqa: E402
from jev_invoice_classify.metrics import counts, percentile  # noqa: E402
from jev_invoice_classify.pipelines.openai import run  # noqa: E402
from jev_invoice_classify.providers.openai import (  # noqa: E402
    DOCUMENT_TYPES,
    OPENAI_INPUT_PRICE_PER_MILLION as INPUT_PRICE_PER_MILLION,
    OPENAI_MODEL as MODEL,
    OPENAI_OUTPUT_PRICE_PER_MILLION as OUTPUT_PRICE_PER_MILLION,
    SCHEMA,
    SYSTEM_PROMPT,
    classify_one as classify,
    usage_value,
)
from jev_invoice_classify.reporting.openai import (  # noqa: E402
    summarize_openai_run,
)


def summarize(
    results: list[dict[str, Any]], elapsed_ms: float, args: Any
) -> dict[str, Any]:
    """Retain the original public helper signature."""

    return summarize_openai_run(
        results,
        elapsed_ms,
        args,
        model=MODEL,
        input_price_per_million=INPUT_PRICE_PER_MILLION,
        output_price_per_million=OUTPUT_PRICE_PER_MILLION,
    )


if __name__ == "__main__":
    main()
