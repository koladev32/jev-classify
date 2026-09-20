"""Convert semantic classifications into deterministic operational routes."""

from .constants import ROUTE_NAMES


def route_for(choice: str, confidence: float, threshold: float | None) -> str:
    """Route low-confidence or unsupported outcomes to manual review."""

    if threshold is not None and confidence < threshold:
        return ROUTE_NAMES["unknown"]
    return ROUTE_NAMES.get(choice, ROUTE_NAMES["unknown"])
