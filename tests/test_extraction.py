"""Tests for invoice field extraction, line-item parsing, JSON output, and validation."""

from __future__ import annotations

import json

from src.extraction.buyer import extract_buyer
from src.extraction.currency import extract_currency
from src.extraction.dates import extract_date, normalize_date
from src.extraction.extract_invoice import extract_invoice_data
from src.extraction.invoice_number import extract_invoice_number
from src.extraction.line_items import extract_line_items
from src.extraction.payment_terms import extract_payment_terms
from src.extraction.supplier import extract_supplier
from src.extraction.totals import (
    extract_all_totals,
    extract_shipping_cost,
    extract_subtotal,
    extract_tax,
    extract_total,
)
from src.extraction.validation import validate_invoice_data

CLEAN_SAMPLE_INVOICE = """
COMMERCIAL INVOICE
Supplier: Meridian Hardware Ltd
Buyer: Summit Manufacturing Co
Invoice No: MH-2026-109
Invoice Date: 2026-11-04
Payment Terms: Net 30 days
Currency: USD

Description               Qty   Unit Price   Total
Electronic components     10    140.00       1,400.00
Steel mounting brackets   5     20.00        100.00

Subtotal: 1,500.00
Tax (10%): 150.00
Shipping: 50.00
Grand Total: USD 1,700.00
"""

BOXED_MULTILINE_INVOICE = """
Exporter ge
Northwind Exports
Invoice Number & Date
NW-8841   05 May 2020
Consignee Buyer (if not Consignee)
Pacific Imports
Terms / Method of Payment
30% DEPOSIT, BALANCE UPON BILL OF LADING
Date of Departure
04 May 2020
Product Code  Description  HS Code  Unit Quantity  Unit Type  Price  Amount
B-STOOL BAR STOOL ALUMINIUM 500 X 3926.00.00 1,450 EACH 19.80 28,710.00
100 X 100MM STAINLESS STEEL
B-TABLE BAR TABLE ALUMINIUM 1000 X 3926.00.00 450 EACH 32.00 14,400.00
600 X 400MM STAINLESS STEEL
Total This Page 1,900 43,110.00
Invoice Total (Incoterms 2020)
FOB   LONG BEACH   USD   43,110.00
"""


def test_invoice_number_extraction() -> None:
    assert extract_invoice_number(CLEAN_SAMPLE_INVOICE) == "MH-2026-109"
    assert extract_invoice_number(BOXED_MULTILINE_INVOICE) == "NW-8841"
    assert extract_invoice_number("Invoice Number: Date\nNo reference") is None
    assert extract_invoice_number("") is None
    assert extract_invoice_number(None) is None


def test_supplier_and_buyer_extraction() -> None:
    assert extract_supplier(CLEAN_SAMPLE_INVOICE) == "Meridian Hardware Ltd"
    assert extract_buyer(CLEAN_SAMPLE_INVOICE) == "Summit Manufacturing Co"

    assert extract_supplier(BOXED_MULTILINE_INVOICE) == "Northwind Exports"
    assert extract_buyer(BOXED_MULTILINE_INVOICE) == "Pacific Imports"

    assert extract_supplier("Just some random text without headers") is None
    assert extract_buyer("Buyer (if not Consignee)\n\nTerms: Net 30") is None


def test_date_extraction_and_normalization() -> None:
    assert extract_date(CLEAN_SAMPLE_INVOICE) == "2026-11-04"
    assert extract_date(BOXED_MULTILINE_INVOICE) == "2020-05-05"
    assert normalize_date("May 05, 2020") == "2020-05-05"
    assert normalize_date("20/12/2026") == "2026-12-20"
    assert normalize_date("not a date") is None
    assert extract_date("No dates here") is None


def test_currency_extraction() -> None:
    assert extract_currency(CLEAN_SAMPLE_INVOICE) == "USD"
    assert extract_currency("Total Due: €450.00") == "EUR"
    assert extract_currency("Amount: £120.50") == "GBP"
    assert extract_currency("Invoice Total: ETB 5,200.00") == "ETB"
    assert extract_currency("Grand Total: 100.00") is None


def test_totals_and_payment_terms_extraction() -> None:
    assert extract_subtotal(CLEAN_SAMPLE_INVOICE) == 1500.0
    assert extract_tax(CLEAN_SAMPLE_INVOICE) == 150.0
    assert extract_shipping_cost(CLEAN_SAMPLE_INVOICE) == 50.0
    assert extract_total(CLEAN_SAMPLE_INVOICE) == 1700.0
    assert extract_payment_terms(CLEAN_SAMPLE_INVOICE) == "Net 30 days"

    totals = extract_all_totals(BOXED_MULTILINE_INVOICE)
    assert totals["subtotal"] == 43110.0
    assert totals["grand_total"] == 43110.0
    assert extract_payment_terms(BOXED_MULTILINE_INVOICE) == "30% DEPOSIT, BALANCE UPON BILL OF LADING"

    assert extract_total("No numeric summary") is None
    assert extract_tax("Tax ID: 12-3456789") is None


def test_line_item_extraction_multiple_formats() -> None:
    clean_items = extract_line_items(CLEAN_SAMPLE_INVOICE)
    assert len(clean_items) == 2
    assert clean_items[0] == {
        "description": "Electronic components",
        "quantity": 10,
        "unit_price": 140.0,
        "total_price": 1400.0,
    }
    assert clean_items[1]["quantity"] == 5
    assert clean_items[1]["total_price"] == 100.0

    boxed_items = extract_line_items(BOXED_MULTILINE_INVOICE)
    assert len(boxed_items) == 2
    assert "BAR STOOL ALUMINIUM" in boxed_items[0]["description"]
    assert "STAINLESS STEEL" in boxed_items[0]["description"]
    assert boxed_items[0]["quantity"] == 1450
    assert boxed_items[0]["unit_price"] == 19.8
    assert boxed_items[0]["total_price"] == 28710.0
    assert boxed_items[1]["quantity"] == 450
    assert boxed_items[1]["total_price"] == 14400.0

    pipe_text = "USB-C Cable | 4 | $12.50 | $50.00\nAdapter | 2 | $25.00 | $50.00"
    pipe_items = extract_line_items(pipe_text)
    assert len(pipe_items) == 2
    assert pipe_items[0]["description"] == "USB-C Cable"
    assert pipe_items[0]["total_price"] == 50.0

    assert extract_line_items("") == []
    assert extract_line_items("Grand Total: 100.00") == []


def test_structured_json_generation_and_missing_fields() -> None:
    complete = extract_invoice_data(CLEAN_SAMPLE_INVOICE, ocr_confidence=92.5)
    assert complete["document_type"] == "commercial_invoice"
    assert complete["invoice_number"] == "MH-2026-109"
    assert complete["supplier"] == "Meridian Hardware Ltd"
    assert complete["buyer"] == "Summit Manufacturing Co"
    assert complete["invoice_date"] == "2026-11-04"
    assert complete["currency"] == "USD"
    assert complete["subtotal"] == 1500.0
    assert complete["tax"] == 150.0
    assert complete["shipping_cost"] == 50.0
    assert complete["grand_total"] == 1700.0
    assert complete["needs_review"] is False
    assert complete["missing_fields"] == []
    assert len(complete["line_items"]) == 2

    # Confirm valid JSON round-trip.
    serialized = json.dumps(complete, indent=2)
    reloaded = json.loads(serialized)
    assert reloaded["grand_total"] == 1700.0

    # Empty input must return nulls and flag needs_review=True (never invent values).
    empty = extract_invoice_data("", ocr_confidence=None)
    assert empty["invoice_number"] is None
    assert empty["supplier"] is None
    assert empty["buyer"] is None
    assert empty["grand_total"] is None
    assert empty["line_items"] == []
    assert empty["needs_review"] is True
    assert "invoice_number" in empty["missing_fields"]


def test_validation_flags_mismatches_and_low_confidence() -> None:
    bad_record = {
        "invoice_number": "INV-1",
        "supplier": "Demo Co",
        "invoice_date": "2026-01-01",
        "currency": "USD",
        "subtotal": 100.0,
        "tax": 10.0,
        "shipping_cost": 0.0,
        "grand_total": 999.0,  # does not reconcile
        "line_items": [
            {"description": "Widget", "quantity": 2, "unit_price": 50.0, "total_price": 120.0}
        ],
    }
    report = validate_invoice_data(bad_record, ocr_confidence=55.0)
    assert report["needs_review"] is True
    assert any("OCR confidence" in w for w in report["warnings"])
    assert any("Totals do not reconcile" in w for w in report["warnings"])
    assert any("math mismatch" in w for w in report["warnings"])
