#!/usr/bin/env python3
"""Backward-compatible entry point for the batched Jev benchmark."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jev_invoice_classify.cli.batch import main, parse_args  # noqa: E402
from jev_invoice_classify.constants import (  # noqa: E402
    DOCUMENT_CRITERIA,
    JEV_INPUT_COST_PER_MILLION as INPUT_COST_PER_MILLION,
    JEV_MODEL as MODEL,
    ROUTE_NAMES,
)
from jev_invoice_classify.metrics import counts as _counts  # noqa: E402
from jev_invoice_classify.metrics import percentile  # noqa: E402
from jev_invoice_classify.pipelines.batch import run  # noqa: E402
from jev_invoice_classify.providers.jev import (  # noqa: E402
    batch_error_result as error_result,
    batch_key,
    classify_batch,
)
from jev_invoice_classify.questions import (  # noqa: E402
    batch_document_type_question as batch_question,
)
from jev_invoice_classify.reporting.batch import (  # noqa: E402
    summarize_batch_run as summarize,
)
from jev_invoice_classify.resilience import (  # noqa: E402
    RequestRateLimiter,
    error_status,
    is_retryable,
    retry_after_seconds,
)
from jev_invoice_classify.resilience.retry import (  # noqa: E402
    RETRYABLE_STATUS_CODES,
)


if __name__ == "__main__":
    main()
