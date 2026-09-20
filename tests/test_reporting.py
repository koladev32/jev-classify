from __future__ import annotations

import argparse
import unittest

from jev_invoice_classify.metrics import percentile
from jev_invoice_classify.providers.openai import (
    OPENAI_INPUT_PRICE_PER_MILLION,
    OPENAI_MODEL,
    OPENAI_OUTPUT_PRICE_PER_MILLION,
)
from jev_invoice_classify.reporting import (
    summarize_openai_run,
    summarize_single_run,
)


class MetricsTests(unittest.TestCase):
    def test_percentile_uses_linear_interpolation(self) -> None:
        self.assertEqual(percentile([10, 20, 30, 40], 0.50), 25.0)
        self.assertIsNone(percentile([], 0.95))

    def test_single_request_summary_contract(self) -> None:
        args = argparse.Namespace(
            concurrency=5,
            timeout=60.0,
            max_retries=2,
            review_threshold=0.9,
        )
        results = [
            {
                "error": None,
                "latency_ms": 100.0,
                "input_tokens": 100,
                "output_tokens": 10,
                "attempts": 1,
                "predicted_type": "invoice",
                "gold_type": "invoice",
                "confidence": 0.98,
                "route": "Invoice Reconciliation Agent",
                "source": "Winuim",
            },
            {
                "error": "TimeoutError: timed out",
                "latency_ms": 300.0,
                "input_tokens": None,
                "output_tokens": None,
                "attempts": 3,
                "predicted_type": None,
                "gold_type": "invoice",
                "confidence": None,
                "route": "Exception Review Agent",
                "source": "amaye15",
            },
        ]

        summary = summarize_single_run(results, elapsed_ms=1_000.0, args=args)

        self.assertEqual(summary["successful"], 1)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["exact_type_accuracy"], 1.0)
        self.assertEqual(summary["throughput_per_second"], 2.0)
        self.assertEqual(summary["retry_attempts_total"], 2)
        self.assertEqual(summary["input_tokens"], 100)

    def test_openai_summary_cost_contract(self) -> None:
        args = argparse.Namespace(concurrency=5, timeout=90.0, max_retries=2)
        result = {
            "error": None,
            "latency_ms": 500.0,
            "input_tokens": 1_000,
            "output_tokens": 100,
            "attempts": 1,
            "predicted_type": "invoice",
            "gold_type": "invoice",
            "confidence": 0.95,
            "route": "Invoice Reconciliation Agent",
        }

        summary = summarize_openai_run(
            [result],
            1_000.0,
            args,
            model=OPENAI_MODEL,
            input_price_per_million=OPENAI_INPUT_PRICE_PER_MILLION,
            output_price_per_million=OPENAI_OUTPUT_PRICE_PER_MILLION,
        )

        self.assertEqual(summary["estimated_cost_usd"], 0.0032)
        self.assertEqual(summary["throughput_per_second"], 1.0)


if __name__ == "__main__":
    unittest.main()
