from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path


LEGACY_TOOLS = Path(__file__).parents[1] / "tools" / "jev-invoice-benchmark"
sys.path.insert(0, str(LEGACY_TOOLS))

import batch_benchmark  # noqa: E402
import benchmark  # noqa: E402
import openai_benchmark  # noqa: E402


def record(source: str, index: int) -> benchmark.Record:
    return benchmark.Record(
        source=source,
        record_id=str(index),
        gold_type="invoice",
        text=f"Invoice number {index}",
    )


class RecordTests(unittest.TestCase):
    def test_text_hash_is_stable_and_short(self) -> None:
        first = record("Winuim", 1)
        second = record("amaye15", 1)

        self.assertEqual(first.text_hash, second.text_hash)
        self.assertEqual(len(first.text_hash), 16)


class SelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            *(record("Winuim", index) for index in range(10)),
            *(record("amaye15", index) for index in range(10)),
            *(record("FATURA2", index) for index in range(10)),
        ]

    def test_sampling_is_deterministic_and_balanced(self) -> None:
        first = benchmark.select_records(self.records, limit=8, seed=42)
        second = benchmark.select_records(self.records, limit=8, seed=42)

        self.assertEqual(first, second)
        counts = benchmark._counts(
            [{"source": item.source} for item in first], "source"
        )
        self.assertEqual(counts, {"FATURA2": 3, "Winuim": 3, "amaye15": 2})

    def test_sampling_requires_one_record_per_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 3"):
            benchmark.select_records(self.records, limit=2, seed=42)


class RoutingTests(unittest.TestCase):
    def test_known_type_routes_to_its_agent(self) -> None:
        self.assertEqual(benchmark.route_for("invoice", 0.99, None), "Ledger Agent")

    def test_low_confidence_and_unknown_types_route_to_review(self) -> None:
        self.assertEqual(
            benchmark.route_for("invoice", 0.89, 0.90), "Watchtower Agent"
        )
        self.assertEqual(
            benchmark.route_for("statement", 0.99, None), "Watchtower Agent"
        )


class MetricsTests(unittest.TestCase):
    def test_percentile_uses_linear_interpolation(self) -> None:
        self.assertEqual(benchmark.percentile([10, 20, 30, 40], 0.50), 25.0)
        self.assertEqual(batch_benchmark.percentile([], 0.95), None)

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
                "route": "Ledger Agent",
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
                "route": "Watchtower Agent",
                "source": "amaye15",
            },
        ]

        summary = benchmark.summarize(results, elapsed_ms=1_000.0, args=args)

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
            "route": "Ledger Agent",
        }

        summary = openai_benchmark.summarize([result], 1_000.0, args)

        self.assertEqual(summary["estimated_cost_usd"], 0.0032)
        self.assertEqual(summary["throughput_per_second"], 1.0)


class RetryTests(unittest.TestCase):
    def test_retryable_statuses_and_error_names(self) -> None:
        rate_limit = type("RateLimit", (Exception,), {"status_code": 429})()
        bad_request = type("BadRequest", (Exception,), {"status_code": 400})()
        timeout = type("APITimeoutError", (Exception,), {})()

        self.assertTrue(batch_benchmark.is_retryable(rate_limit))
        self.assertFalse(batch_benchmark.is_retryable(bad_request))
        self.assertTrue(batch_benchmark.is_retryable(timeout))

    def test_retry_after_supports_attributes_and_headers(self) -> None:
        milliseconds = type("Error", (Exception,), {"retry_after_ms": 2_500})()
        seconds = type(
            "Error", (Exception,), {"headers": {"Retry-After": "3.5"}}
        )()

        self.assertEqual(batch_benchmark.retry_after_seconds(milliseconds), 2.5)
        self.assertEqual(batch_benchmark.retry_after_seconds(seconds), 3.5)

    def test_batch_keys_are_stable_and_unique_by_index(self) -> None:
        item = record("Winuim", 7)

        self.assertEqual(
            batch_benchmark.batch_key(3, item), f"doc_3_{item.text_hash}"
        )
        self.assertNotEqual(
            batch_benchmark.batch_key(3, item),
            batch_benchmark.batch_key(4, item),
        )


if __name__ == "__main__":
    unittest.main()
