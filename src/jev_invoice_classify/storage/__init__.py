"""Durable append-only benchmark storage."""

from .jsonl import append_jsonl, read_jsonl

__all__ = ["append_jsonl", "read_jsonl"]
