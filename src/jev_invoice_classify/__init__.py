"""Document classification and routing benchmark backend."""

from .constants import DOCUMENT_CRITERIA, JEV_MODEL, ROUTE_NAMES
from .models import Record
from .routing import route_for

__all__ = [
    "DOCUMENT_CRITERIA",
    "JEV_MODEL",
    "ROUTE_NAMES",
    "Record",
    "route_for",
]
