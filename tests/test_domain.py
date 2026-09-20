from __future__ import annotations

import unittest

from jev_invoice_classify.datasets import select_records
from jev_invoice_classify.metrics import counts
from jev_invoice_classify.models import Record
from jev_invoice_classify.providers.jev import batch_key
from jev_invoice_classify.routing import route_for


def record(source: str, index: int) -> Record:
    return Record(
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

    def test_batch_keys_are_stable_and_unique_by_index(self) -> None:
        item = record("Winuim", 7)

        self.assertEqual(batch_key(3, item), f"doc_3_{item.text_hash}")
        self.assertNotEqual(batch_key(3, item), batch_key(4, item))


class SelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            *(record("Winuim", index) for index in range(10)),
            *(record("amaye15", index) for index in range(10)),
            *(record("FATURA2", index) for index in range(10)),
        ]

    def test_sampling_is_deterministic_and_balanced(self) -> None:
        first = select_records(self.records, limit=8, seed=42)
        second = select_records(self.records, limit=8, seed=42)

        self.assertEqual(first, second)
        source_counts = counts([{"source": item.source} for item in first], "source")
        self.assertEqual(
            source_counts, {"FATURA2": 3, "Winuim": 3, "amaye15": 2}
        )

    def test_sampling_requires_one_record_per_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 3"):
            select_records(self.records, limit=2, seed=42)


class RoutingTests(unittest.TestCase):
    def test_known_type_routes_to_its_agent(self) -> None:
        self.assertEqual(
            route_for("invoice", 0.99, None), "Invoice Reconciliation Agent"
        )

    def test_low_confidence_and_unknown_types_route_to_review(self) -> None:
        self.assertEqual(
            route_for("invoice", 0.89, 0.90), "Exception Review Agent"
        )
        self.assertEqual(
            route_for("statement", 0.99, None), "Exception Review Agent"
        )


if __name__ == "__main__":
    unittest.main()
