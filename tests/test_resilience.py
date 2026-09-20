from __future__ import annotations

import unittest

from jev_invoice_classify.resilience import (
    is_retryable,
    retry_after_seconds,
)


class RetryTests(unittest.TestCase):
    def test_retryable_statuses_and_error_names(self) -> None:
        rate_limit = type("RateLimit", (Exception,), {"status_code": 429})()
        bad_request = type("BadRequest", (Exception,), {"status_code": 400})()
        timeout = type("APITimeoutError", (Exception,), {})()

        self.assertTrue(is_retryable(rate_limit))
        self.assertFalse(is_retryable(bad_request))
        self.assertTrue(is_retryable(timeout))

    def test_retry_after_supports_attributes_and_headers(self) -> None:
        milliseconds = type("Error", (Exception,), {"retry_after_ms": 2_500})()
        seconds = type(
            "Error", (Exception,), {"headers": {"Retry-After": "3.5"}}
        )()

        self.assertEqual(retry_after_seconds(milliseconds), 2.5)
        self.assertEqual(retry_after_seconds(seconds), 3.5)


if __name__ == "__main__":
    unittest.main()
