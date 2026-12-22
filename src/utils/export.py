"""Export helpers turning structured invoice data into spreadsheet-friendly CSV."""

from __future__ import annotations

import csv
import io
from typing import Any


CSV_COLUMNS: tuple[str, ...] = (
    "invoice_number",
    "invoice_date",
    "supplier",
    "buyer",
    "currency",
    "payment_terms",
    "subtotal",
    "tax",
    "shipping_cost",
    "grand_total",
    "needs_review",
    "item_description",
    "quantity",
    "unit_price",
    "total_price",
)


def invoice_to_csv(invoice_data: dict[str, Any]) -> str:
    """Serialize an extracted commercial invoice and its line items into CSV text.

    Each line item becomes one row repeating the invoice header fields so the file
    imports directly into Excel, Google Sheets, or Pandas. If no line items exist,
    a single header-summary row is emitted instead.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()

    header = {
        "invoice_number": invoice_data.get("invoice_number") or "",
        "invoice_date": invoice_data.get("invoice_date") or "",
        "supplier": invoice_data.get("supplier") or "",
        "buyer": invoice_data.get("buyer") or "",
        "currency": invoice_data.get("currency") or "",
        "payment_terms": invoice_data.get("payment_terms") or "",
        "subtotal": "" if invoice_data.get("subtotal") is None else invoice_data["subtotal"],
        "tax": "" if invoice_data.get("tax") is None else invoice_data["tax"],
        "shipping_cost": "" if invoice_data.get("shipping_cost") is None else invoice_data["shipping_cost"],
        "grand_total": "" if invoice_data.get("grand_total") is None else invoice_data["grand_total"],
        "needs_review": bool(invoice_data.get("needs_review", True)),
    }

    items = invoice_data.get("line_items") or []
    if not items:
        writer.writerow(
            {
                **header,
                "item_description": "",
                "quantity": "",
                "unit_price": "",
                "total_price": "",
            }
        )
    else:
        for item in items:
            writer.writerow(
                {
                    **header,
                    "item_description": item.get("description") or "",
                    "quantity": "" if item.get("quantity") is None else item["quantity"],
                    "unit_price": "" if item.get("unit_price") is None else item["unit_price"],
                    "total_price": "" if item.get("total_price") is None else item["total_price"],
                }
            )

    return buffer.getvalue()
