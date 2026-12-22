"""Line-item table extraction for commercial invoices."""

from __future__ import annotations

import re
from typing import Any

_NON_ITEM_LINE = re.compile(
    r"^\s*(?:sub[\s\-]?total|grand\s+total|invoice\s+total|total\s+this\s+page|"
    r"consignment\s+total|tax|vat|gst|shipping|freight|delivery|handling|"
    r"balance\s+due|amount\s+due|total|discount|bank|swift|account|page|"
    r"product\s+code|description|item\s+description|qty|quantity|unit\s+price|"
    r"incodocs|powered\s+by|additional\s+information|beneficiary|place\s+and\s+date)\b",
    re.IGNORECASE,
)

_UNIT_WORDS = r"(?:EACH|EA|PCS?|PIECES?|UNITS?|SETS?|BOX(?:ES)?|CTN|CARTONS?|KG|G|LBS?|M|CM|MM|HRS?|HOURS?|DAYS?|PACKS?|PAIRS?|LOTS?)"
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PRICE = r"(?:[$€£¥]|USD|EUR|GBP|ETB|AUD|CAD)?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?)"

# Pattern 1: Pipe-delimited table rows: Description | Qty | Unit Price | Total
_PIPE_ROW = re.compile(
    rf"^\s*(.+?)\s*\|\s*({_NUM})\s*\|\s*{_PRICE}\s*\|\s*{_PRICE}\s*$",
    re.IGNORECASE,
)

# Pattern 2: Commercial invoice row with optional HS code and unit word:
# e.g. "B-STOOL BAR STOOL ALUMINIUM 500 X 3926.00.00 1,450 EACH 19.80 28,710.00"
_COMMERCIAL_ROW = re.compile(
    rf"^\s*(?:[A-Z0-9][A-Z0-9\-]{{1,15}}\s+)?(.+?)\s+(?:\d{{4}}\.\d{{2}}(?:\.\d{{2}})?\s+)?({_NUM})\s+{_UNIT_WORDS}\s+{_PRICE}\s+{_PRICE}\s*$",
    re.IGNORECASE,
)

# Pattern 3: Standard 4-column space-aligned row:
# e.g. "Electronic components   10   140.00   1,400.00"
_STANDARD_ROW = re.compile(
    rf"^\s*(.+?)\s+({_NUM})\s+(?:{_UNIT_WORDS}\s+)?{_PRICE}\s+{_PRICE}\s*$",
    re.IGNORECASE,
)


def _to_number(raw: str) -> float | None:
    cleaned = raw.strip().replace(",", "").replace(" ", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_qty(value: float) -> int | float:
    return int(value) if value.is_integer() else round(value, 3)


def _looks_like_description(desc: str) -> bool:
    cleaned = desc.strip()
    if len(cleaned) < 2:
        return False
    if not any(ch.isalpha() for ch in cleaned):
        return False
    if _NON_ITEM_LINE.match(cleaned):
        return False
    return True


def _clean_description(desc: str) -> str:
    cleaned = re.sub(r"\s+", " ", desc).strip(" |:;,-_=")
    # Remove isolated OCR border artifacts like " = " between description tokens.
    cleaned = re.sub(r"\s+[=|~]\s+", " ", cleaned)
    # Remove trailing HS code if OCR kept it adjacent to the description.
    cleaned = re.sub(r"\s+\d{4}\.\d{2}(?:\.\d{2})?$", "", cleaned).strip()
    return cleaned


def _math_matches(qty: float, unit_price: float, total_price: float) -> bool:
    expected = qty * unit_price
    tolerance = max(0.05, 0.02 * abs(total_price))
    return abs(expected - total_price) <= tolerance


def _try_parse_row(line: str) -> dict[str, Any] | None:
    if not line or _NON_ITEM_LINE.match(line):
        return None

    for pattern in (_PIPE_ROW, _COMMERCIAL_ROW, _STANDARD_ROW):
        match = pattern.match(line)
        if not match:
            continue

        desc = _clean_description(match.group(1))
        if not _looks_like_description(desc):
            continue

        qty = _to_number(match.group(2))
        unit_price = _to_number(match.group(3))
        total_price = _to_number(match.group(4))

        if qty is None or unit_price is None or total_price is None:
            continue
        if qty <= 0 or unit_price < 0 or total_price < 0:
            continue

        # For the looser _STANDARD_ROW pattern, require arithmetic consistency
        # (or decimal prices) so random addresses/phone numbers are not mistaken for items.
        if pattern is _STANDARD_ROW:
            has_decimals = ("." in match.group(3)) or ("." in match.group(4))
            if not _math_matches(qty, unit_price, total_price) and not has_decimals:
                continue

        return {
            "description": desc,
            "quantity": _normalize_qty(qty),
            "unit_price": round(unit_price, 2),
            "total_price": round(total_price, 2),
        }

    return None


def extract_line_items(text: str | None) -> list[dict[str, Any]]:
    """Extract structured invoice line items from OCR text.

    Each returned item contains ``description``, ``quantity``, ``unit_price``,
    and ``total_price``. When OCR lines are unclear, ambiguous rows are skipped
    rather than inventing numeric values.
    """
    if not text or not text.strip():
        return []

    items: list[dict[str, Any]] = []
    lines = [line.strip() for line in text.splitlines()]

    for idx, line in enumerate(lines):
        if not line:
            continue

        parsed = _try_parse_row(line)
        if parsed is None:
            continue

        # Append a wrapped continuation line when the next line looks like pure specs
        # (e.g., "100 X 100MM STAINLESS STEEL") and has no trailing price triple.
        if idx + 1 < len(lines):
            next_line = lines[idx + 1].strip()
            if (
                next_line
                and len(next_line) <= 60
                and not _NON_ITEM_LINE.match(next_line)
                and _try_parse_row(next_line) is None
                and re.search(r"[A-Za-z]{3,}", next_line)
                and not re.search(r"\b\d+\.\d{2}\b", next_line)
                and re.search(r"(?:\bMM\b|\bCM\b|\bSTEEL\b|\bWOOD\b|\bCOLOR\b|\bSIZE\b|^\d+\s*[Xx]\s*\d+)", next_line, re.IGNORECASE)
            ):
                parsed["description"] = f"{parsed['description']} {next_line}".strip()

        items.append(parsed)

    return items
