"""Tests for CSV export formatting and empty/multi-item invoice handling."""

from __future__ import annotations

import csv
import io

from src.utils.export import CSV_COLUMNS, invoice_to_csv


def test_invoice_to_csv_multiple_line_items() -> None:
    invoice = {
        "invoice_number": "INV-2026-01",
        "invoice_date": "2026-12-22",
        "supplier": "ABC Trading, Ltd",
        "buyer": "XYZ Importers",
        "currency": "USD",
        "payment_terms": "Net 30",
        "subtotal": 1400.0,
        "tax": 0.0,
        "shipping_cost": 100.0,
        "grand_total": 1500.0,
        "needs_review": False,
        "line_items": [
            {"description": "Widget A", "quantity": 10, "unit_price": 100.0, "total_price": 1000.0},
            {"description": "Widget B", "quantity": 4, "unit_price": 100.0, "total_price": 400.0},
        ],
    }

    csv_text = invoice_to_csv(invoice)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == 2
    assert rows[0]["supplier"] == "ABC Trading, Ltd"
    assert rows[0]["item_description"] == "Widget A"
    assert rows[0]["total_price"] == "1000.0"
    assert rows[1]["item_description"] == "Widget B"
    assert rows[1]["needs_review"] == "False"


def test_invoice_to_csv_without_line_items() -> None:
    invoice = {
        "invoice_number": None,
        "supplier": "Solo Co",
        "grand_total": 250.0,
        "needs_review": True,
        "line_items": [],
    }
    rows = list(csv.DictReader(io.StringIO(invoice_to_csv(invoice))))
    assert len(rows) == 1
    assert rows[0]["invoice_number"] == ""
    assert rows[0]["supplier"] == "Solo Co"
    assert rows[0]["grand_total"] == "250.0"
    assert rows[0]["item_description"] == ""
    assert rows[0]["needs_review"] == "True"
