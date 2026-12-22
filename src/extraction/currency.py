"""Currency detection for commercial invoices."""

from __future__ import annotations

import re

_CURRENCY_CODES: tuple[str, ...] = (
    "USD",
    "EUR",
    "GBP",
    "ETB",
    "AUD",
    "CAD",
    "JPY",
    "CNY",
    "CHF",
    "KES",
    "INR",
    "AED",
    "SAR",
    "ZAR",
    "NZD",
    "SGD",
    "HKD",
)

_CODE_PATTERN = re.compile(r"\b(" + "|".join(_CURRENCY_CODES) + r")\b", re.IGNORECASE)

_SYMBOL_MAP: tuple[tuple[str, str], ...] = (
    ("€", "EUR"),
    ("£", "GBP"),
    ("¥", "JPY"),
    ("$", "USD"),
)

_TOTAL_LINE_PATTERN = re.compile(
    r"(?:grand\s+total|invoice\s+total|total\s+amount|amount\s+due|balance\s+due|subtotal|total)",
    re.IGNORECASE,
)


def _find_currency_in_snippet(snippet: str) -> str | None:
    code_match = _CODE_PATTERN.search(snippet)
    if code_match:
        return code_match.group(1).upper()

    for symbol, iso_code in _SYMBOL_MAP:
        if symbol in snippet:
            return iso_code

    return None


def extract_currency(text: str | None) -> str | None:
    """Extract the invoice currency ISO code (e.g., USD, EUR, ETB), or None."""
    if not text or not text.strip():
        return None

    lines = text.splitlines()

    # Pass 1: prefer currency shown on total / summary lines.
    for idx, line in enumerate(lines):
        if _TOTAL_LINE_PATTERN.search(line):
            found = _find_currency_in_snippet(line)
            if found:
                return found
            if idx + 1 < len(lines):
                found = _find_currency_in_snippet(lines[idx + 1])
                if found:
                    return found

    # Pass 2: explicit "Currency: XXX" label.
    labeled = re.search(r"Currency\s*[:\-]?\s*([A-Z]{3})\b", text, re.IGNORECASE)
    if labeled and labeled.group(1).upper() in _CURRENCY_CODES:
        return labeled.group(1).upper()

    # Pass 3: ISO currency code anywhere in the document.
    code_match = _CODE_PATTERN.search(text)
    if code_match:
        return code_match.group(1).upper()

    # Pass 4: unambiguous currency symbols.
    for symbol, iso_code in _SYMBOL_MAP:
        if symbol in text:
            return iso_code

    return None
