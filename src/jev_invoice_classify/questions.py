"""TypeSafe Choice questions used for document classification."""

try:
    from typesafe_sdk import Choice
except ImportError as error:  # pragma: no cover - exercised by CLI environments
    raise SystemExit(
        "Install dependencies first: python3 -m pip install typesafe-sdk"
    ) from error

from .constants import DOCUMENT_CRITERIA


def document_type_question() -> Choice:
    return Choice(
        instructions=(
            "Classify the document into exactly one document type for routing. "
            "Use the document content only. Do not infer a type from dataset names "
            "or metadata."
        ),
        criteria=DOCUMENT_CRITERIA,
    )


def batch_document_type_question(key: str) -> Choice:
    return Choice(
        instructions=(
            f"Classify the invoice document at `documents.{key}` into exactly one "
            "document type for routing. Use the document content only. Do not infer "
            "a type from dataset names or metadata."
        ),
        criteria=DOCUMENT_CRITERIA,
    )
