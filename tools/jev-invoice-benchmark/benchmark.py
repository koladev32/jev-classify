#!/usr/bin/env python3
"""Backward-compatible entry point for the single-document Jev benchmark."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jev_invoice_classify.cli.single import main, parse_args  # noqa: E402
from jev_invoice_classify.constants import (  # noqa: E402
    DOCUMENT_CRITERIA,
    JEV_MODEL as MODEL,
    ROUTE_NAMES,
)
from jev_invoice_classify.datasets import (  # noqa: E402
    load_records,
    read_amaye15,
    read_fatura2,
    read_winuim,
    select_records,
)
from jev_invoice_classify.metrics import counts as _counts  # noqa: E402
from jev_invoice_classify.metrics import percentile  # noqa: E402
from jev_invoice_classify.models import Record  # noqa: E402
from jev_invoice_classify.pipelines.single import run  # noqa: E402
from jev_invoice_classify.providers.jev import (  # noqa: E402
    classify_one as classify,
    usage_values,
)
from jev_invoice_classify.questions import (  # noqa: E402
    document_type_question as question,
)
from jev_invoice_classify.reporting.single import (  # noqa: E402
    source_summary as _source_summary,
)
from jev_invoice_classify.reporting.single import (  # noqa: E402
    summarize_single_run as summarize,
)
from jev_invoice_classify.routing import route_for  # noqa: E402
from jev_invoice_classify.time import now_iso  # noqa: E402


if __name__ == "__main__":
    main()
