"""Time helpers used in persisted benchmark events."""

from datetime import UTC, datetime


def now_iso() -> str:
    return datetime.now(UTC).isoformat()
