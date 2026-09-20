"""Core data structures shared by readers and classification pipelines."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    """A normalized text document and its optional evaluation label."""

    source: str
    record_id: str
    gold_type: str | None
    text: str

    @property
    def text_hash(self) -> str:
        """Return a compact stable identifier without persisting document text."""

        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]
