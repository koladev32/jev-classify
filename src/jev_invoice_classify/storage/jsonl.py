"""Small JSONL primitives used by resumable pipelines."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, TextIO


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield valid JSON objects and ignore interrupted or malformed lines."""

    if not path.exists():
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value


def append_jsonl(stream: TextIO, values: Iterable[dict[str, Any]]) -> None:
    """Append and flush complete events so interrupted runs remain resumable."""

    for value in values:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    stream.flush()
