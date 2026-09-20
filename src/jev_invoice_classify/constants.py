"""Stable classification taxonomy, route names, and measured prices."""

JEV_MODEL = "jev-latest"
JEV_INPUT_COST_PER_MILLION = 0.042

DOCUMENT_CRITERIA = {
    "invoice": (
        "A request for payment for goods or services, including tax or "
        "commercial invoices."
    ),
    "receipt": (
        "Proof that a purchase or payment occurred, typically issued at point of sale."
    ),
    "credit_note": "A document reducing, reversing, or correcting a prior invoice.",
    "debit_note": "A document increasing or adding to an amount owed.",
    "unknown": "The document type cannot be determined reliably from the text.",
}

ROUTE_NAMES = {
    "invoice": "Invoice Reconciliation Agent",
    "receipt": "Receipt Verification Agent",
    "credit_note": "Credit Note Agent",
    "debit_note": "Debit Note Agent",
    "unknown": "Exception Review Agent",
}
