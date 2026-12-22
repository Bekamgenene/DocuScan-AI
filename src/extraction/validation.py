"""Validation and human-review flagging for extracted invoice records."""

from __future__ import annotations

from typing import Any

REQUIRED_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "supplier",
    "invoice_date",
    "currency",
    "grand_total",
)


def validate_invoice_data(
    data: dict[str, Any],
    ocr_confidence: float | None = None,
    min_ocr_confidence: float = 70.0,
) -> dict[str, Any]:
    """Inspect extracted fields and line items to flag uncertain results.

    Returns a dictionary containing:
      - ``needs_review``: True if any required field is missing, suspicious, or OCR is weak.
      - ``missing_fields``: list of missing required field names.
      - ``warnings``: human-readable explanations for manual verification.
      - ``ocr_confidence``: forwarded average OCR confidence (0-100) or None.
    """
    missing_fields = [
        field for field in REQUIRED_FIELDS if data.get(field) in (None, "", [])
    ]
    warnings: list[str] = []

    if missing_fields:
        warnings.append(
            f"Missing required field(s): {', '.join(missing_fields)}."
        )

    if ocr_confidence is not None and ocr_confidence < min_ocr_confidence:
        warnings.append(
            f"Low average OCR confidence ({ocr_confidence:.1f}% < {min_ocr_confidence:.0f}%). "
            "Please verify extracted text and values carefully."
        )

    # Check for negative or implausible amounts.
    for amount_field in ("subtotal", "tax", "shipping_cost", "grand_total"):
        val = data.get(amount_field)
        if isinstance(val, (int, float)) and val < 0:
            warnings.append(f"Field '{amount_field}' has a negative value ({val}).")

    subtotal = data.get("subtotal")
    tax = data.get("tax")
    shipping = data.get("shipping_cost")
    grand_total = data.get("grand_total")

    # Reconcile subtotal + tax + shipping vs grand_total when subtotal and grand_total exist.
    if isinstance(subtotal, (int, float)) and isinstance(grand_total, (int, float)):
        component_sum = subtotal + (tax or 0.0) + (shipping or 0.0)
        tolerance = max(0.05, 0.01 * abs(grand_total))
        if abs(component_sum - grand_total) > tolerance:
            warnings.append(
                f"Totals do not reconcile: subtotal ({subtotal:,.2f}) + tax ({(tax or 0.0):,.2f}) "
                f"+ shipping ({(shipping or 0.0):,.2f}) = {component_sum:,.2f}, "
                f"but grand_total is {grand_total:,.2f}."
            )

    # Validate extracted line items.
    line_items = data.get("line_items") or []
    if not line_items:
        warnings.append("No line items could be automatically extracted; manual entry may be required.")
    else:
        items_sum = 0.0
        for idx, item in enumerate(line_items, start=1):
            qty = item.get("quantity")
            unit_price = item.get("unit_price")
            total_price = item.get("total_price")
            if all(isinstance(v, (int, float)) for v in (qty, unit_price, total_price)):
                expected = qty * unit_price
                tolerance = max(0.05, 0.02 * abs(total_price))
                if abs(expected - total_price) > tolerance:
                    warnings.append(
                        f"Line item #{idx} math mismatch: {qty} × {unit_price:,.2f} = {expected:,.2f}, "
                        f"extracted total_price = {total_price:,.2f}."
                    )
                items_sum += total_price

        reference_total = subtotal if isinstance(subtotal, (int, float)) else grand_total
        if isinstance(reference_total, (int, float)) and items_sum > 0:
            tolerance = max(0.50, 0.02 * abs(reference_total))
            if abs(items_sum - reference_total) > tolerance:
                warnings.append(
                    f"Sum of line items ({items_sum:,.2f}) differs from "
                    f"{'subtotal' if isinstance(subtotal, (int, float)) else 'grand_total'} "
                    f"({reference_total:,.2f}). Additional fees or missed rows may exist."
                )

    return {
        "needs_review": bool(warnings),
        "missing_fields": missing_fields,
        "warnings": warnings,
        "ocr_confidence": round(ocr_confidence, 2) if ocr_confidence is not None else None,
    }
