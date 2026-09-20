from __future__ import annotations

import argparse
import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from jev_invoice_classify.models import Record
from jev_invoice_classify.providers.jev import classify_batch, classify_one
from jev_invoice_classify.storage import read_jsonl


class FakeJevClient:
    def __init__(self, answers: dict[str, object]) -> None:
        self.answers = answers
        self.requests: list[dict[str, object]] = []

    async def system_one(self, **request: object) -> object:
        self.requests.append(request)
        return SimpleNamespace(
            answers=self.answers,
            usage=SimpleNamespace(input_tokens=120, output_tokens=12),
        )


class ImmediateLimiter:
    async def acquire(self) -> None:
        return None


def answer(choice: str = "invoice", confidence: float = 0.98) -> object:
    return SimpleNamespace(
        choice=choice,
        confidence=confidence,
        probabilities={choice: confidence, "unknown": 1 - confidence},
    )


class JevProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_classifier_preserves_request_and_result_contract(self) -> None:
        client = FakeJevClient({"document_type": answer()})
        item = Record("Winuim", "42", "invoice", "Invoice total: 10.00")
        args = argparse.Namespace(
            max_retries=0,
            retry_backoff=0.0,
            timeout=60.0,
            review_threshold=0.9,
        )

        result = await classify_one(client, item, asyncio.Semaphore(1), args)

        self.assertEqual(result["predicted_type"], "invoice")
        self.assertEqual(result["route"], "Invoice Reconciliation Agent")
        self.assertEqual(result["input_tokens"], 120)
        self.assertEqual(client.requests[0]["state"], {"document_text": item.text})

    async def test_batch_classifier_creates_one_question_per_document(self) -> None:
        records = [
            Record("Winuim", "1", "invoice", "Invoice one"),
            Record("Winuim", "2", "receipt", "Receipt two"),
        ]
        args = argparse.Namespace(
            batch_size=2,
            max_retries=0,
            retry_backoff=0.0,
            max_retry_delay=30.0,
            timeout=60.0,
            review_threshold=None,
        )
        keys = [f"doc_{index}_{item.text_hash}" for index, item in enumerate(records)]
        client = FakeJevClient(
            {keys[0]: answer("invoice"), keys[1]: answer("receipt")}
        )

        batch, results = await classify_batch(
            client, 0, records, ImmediateLimiter(), args
        )

        self.assertEqual(batch["records"], 2)
        self.assertEqual(len(client.requests[0]["questions"]), 2)
        self.assertEqual(
            [result["predicted_type"] for result in results],
            ["invoice", "receipt"],
        )


class JsonlStorageTests(unittest.TestCase):
    def test_reader_ignores_an_interrupted_final_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text('{"record_id": "1"}\n{"record_id":', encoding="utf-8")

            self.assertEqual(list(read_jsonl(path)), [{"record_id": "1"}])


if __name__ == "__main__":
    unittest.main()
