"""Classify provider failures and respect server-directed retry delays."""

from __future__ import annotations


RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}


def error_status(error: BaseException) -> int | None:
    value = getattr(error, "status", None) or getattr(error, "status_code", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def retry_after_seconds(error: BaseException) -> float | None:
    retry_after_ms = getattr(error, "retry_after_ms", None)
    if retry_after_ms is not None:
        return max(0.0, float(retry_after_ms) / 1_000)

    headers = getattr(error, "headers", None) or {}
    for name in ("retry-after-ms", "Retry-After", "retry-after"):
        value = headers.get(name) if hasattr(headers, "get") else None
        if value is not None:
            try:
                parsed = float(value)
                return parsed / 1_000 if "ms" in name.lower() else parsed
            except (TypeError, ValueError):
                return None
    return None


def is_retryable(error: BaseException) -> bool:
    status = error_status(error)
    if status is not None:
        return status in RETRYABLE_STATUS_CODES
    name = type(error).__name__.lower()
    return any(
        token in name
        for token in ("connection", "timeout", "ratelimit", "internalserver")
    )
