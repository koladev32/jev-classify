"""Shared Jev response helpers."""

from __future__ import annotations

from typing import Any


def usage_values(response: Any) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None, None
    return getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)
