"""Orchestrator that turns raw OCR text into a structured commercial invoice record."""

from __future__ import annotations

from typing import Any

from src.extraction.buyer import extract_buyer
from src.extraction.currency import extract_currency
from src.extraction.dates import extract_date
from src.extraction.invoice_number import extract_invoice_number
from src.extraction.line_items import extract_line_items
from src.extraction.payment_terms import extract_payment_terms
from src.extraction.supplier import extract_supplier
from src.extraction.totals import extract_all_totals
from src.extraction.validation import validate_invoice_data


def extract_invoice_data(
    text: str | None,
    ocr_confidence: float | None = None,
) -> dict[str, Any]:
    """Extract structured commercial invoice fields from raw OCR text.

    Missing fields are always returned as ``None`` (serialized to ``null`` in JSON)
    rather than fabricated. Review flags are computed automatically.
    """
    safe_text = text or ""
    totals = extract_all_totals(safe_text)
    line_items = extract_line_items(safe_text)

    invoice_data: dict[str, Any] = {
        "document_type": "commercial_invoice",
        "invoice_number": extract_invoice_number(safe_text),
        "supplier": extract_supplier(safe_text),
        "buyer": extract_buyer(safe_text),
        "invoice_date": extract_date(safe_text),
        "currency": extract_currency(safe_text),
        "subtotal": totals["subtotal"],
        "tax": totals["tax"],
        "shipping_cost": totals["shipping_cost"],
        "grand_total": totals["grand_total"],
        "payment_terms": extract_payment_terms(safe_text),
        "line_items": line_items,
    }

    review = validate_invoice_data(invoice_data, ocr_confidence=ocr_confidence)
    invoice_data["needs_review"] = review["needs_review"]
    invoice_data["missing_fields"] = review["missing_fields"]
    invoice_data["warnings"] = review["warnings"]
    invoice_data["ocr_confidence"] = review["ocr_confidence"]

    return invoice_data
