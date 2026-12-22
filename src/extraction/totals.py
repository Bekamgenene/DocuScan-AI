"""Extraction of subtotal, tax, shipping cost, and grand total amounts."""

from __future__ import annotations

import re

_AMOUNT_TOKEN = r"(?:USD|EUR|GBP|ETB|AUD|CAD|JPY|CNY|CHF|KES|INR|\$|€|£|¥)?\s*([\d]{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"


def parse_amount(raw: str | None) -> float | None:
    """Parse a formatted currency string (e.g. '1,400.00') into a float."""
    if not raw:
        return None
    cleaned = raw.strip().replace(",", "").replace(" ", "")
    try:
        value = float(cleaned)
        return round(value, 2)
    except ValueError:
        return None


def _extract_amount_from_patterns(text: str, patterns: tuple[str, ...]) -> float | None:
    for pattern in patterns:
        matches = list(re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE))
        if matches:
            # Prefer the last match in a document for totals (summary sits at the bottom).
            value = parse_amount(matches[-1].group(1))
            if value is not None:
                return value
    return None


def extract_subtotal(text: str | None) -> float | None:
    """Extract subtotal / consignment total before tax and shipping."""
    if not text or not text.strip():
        return None

    patterns = (
        rf"\bSub[\s\-]?Total\b\s*[:\-]?\s*{_AMOUNT_TOKEN}",
        rf"\bNet\s+Amount\b\s*[:\-]?\s*{_AMOUNT_TOKEN}",
        rf"\bConsignment\s+Total\b[^\n\d]{{0,20}}(?:\d[\d,]*\s+)?{_AMOUNT_TOKEN}\s*$",
        rf"\bTotal\s+This\s+Page\b[^\n\d]{{0,20}}(?:\d[\d,]*\s+)?{_AMOUNT_TOKEN}\s*$",
    )
    return _extract_amount_from_patterns(text, patterns)


def extract_tax(text: str | None) -> float | None:
    """Extract tax / VAT / GST amount (avoids matching 'Tax ID' or percentages)."""
    if not text or not text.strip():
        return None

    patterns = (
        rf"\b(?:Sales\s+)?Tax(?:\s*\(\s*\d+(?:\.\d+)?%\s*\))?\s*[:\-]\s*{_AMOUNT_TOKEN}",
        rf"\bVAT(?:\s*\(\s*\d+(?:\.\d+)?%\s*\))?\s*[:\-]?\s*{_AMOUNT_TOKEN}",
        rf"\bGST(?:\s*\(\s*\d+(?:\.\d+)?%\s*\))?\s*[:\-]?\s*{_AMOUNT_TOKEN}",
        rf"^\s*Tax\s+{_AMOUNT_TOKEN}\s*$",
    )
    return _extract_amount_from_patterns(text, patterns)


def extract_shipping_cost(text: str | None) -> float | None:
    """Extract shipping, freight, delivery, or handling cost."""
    if not text or not text.strip():
        return None

    patterns = (
        rf"\b(?:Shipping(?:\s+Cost|\s+Fee|\s+&\s+Handling)?|Freight(?:\s+Cost|\s+Charges?)?|Delivery(?:\s+Fee|\s+Cost)?|Handling(?:\s+Fee)?|Postage)\s*[:\-]?\s*{_AMOUNT_TOKEN}",
    )
    return _extract_amount_from_patterns(text, patterns)


def extract_total(text: str | None) -> float | None:
    """Extract the grand/invoice total amount (kept as primary compatibility helper)."""
    if not text or not text.strip():
        return None

    # Highest-priority explicit total labels.
    explicit_patterns = (
        rf"\b(?:Grand\s+Total|Invoice\s+Total|Total\s+Amount|Total\s+Due|Balance\s+Due|Amount\s+Due)\s*(?:\([^)\n]*\))?\s*[:\-]?\s*{_AMOUNT_TOKEN}",
    )
    amount = _extract_amount_from_patterns(text, explicit_patterns)
    if amount is not None:
        return amount

    # Handle two-line commercial invoice totals like:
    #   Invoice Total (Incoterms 2020)
    #   FOB   LONG BEACH   USD   44,210.00
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if re.search(r"\b(?:Grand\s+Total|Invoice\s+Total|Total\s+Amount|Balance\s+Due)\b", line, re.IGNORECASE):
            for offset in (1, 2):
                if idx + offset >= len(lines):
                    break
                amounts = re.findall(r"\b(\d{1,3}(?:,\d{3})*\.\d{2}|\d+\.\d{2})\b", lines[idx + offset])
                if amounts:
                    parsed = parse_amount(amounts[-1])
                    if parsed is not None:
                        return parsed

    # Fallback: standalone "Total" line that is NOT "Subtotal" / "Total This Page".
    for line in reversed(lines):
        if re.search(r"\b(?:sub[\s\-]?total|consignment\s+total|total\s+this\s+page)\b", line, re.IGNORECASE):
            continue
        match = re.search(rf"^\s*Total\s*[:\-]?\s*{_AMOUNT_TOKEN}\s*$", line, re.IGNORECASE)
        if match:
            parsed = parse_amount(match.group(1))
            if parsed is not None:
                return parsed

    return None


def extract_all_totals(text: str | None) -> dict[str, float | None]:
    """Return subtotal, tax, shipping_cost, and grand_total in one dictionary."""
    return {
        "subtotal": extract_subtotal(text),
        "tax": extract_tax(text),
        "shipping_cost": extract_shipping_cost(text),
        "grand_total": extract_total(text),
    }
