"""Buyer / consignee / customer name extraction."""

from __future__ import annotations

import re

_INLINE_PATTERNS: tuple[str, ...] = (
    r"^\s*(?:Buyer|Customer|Importer|Bill\s+To|Sold\s+To|Billed\s+To|Ship\s+To|Consignee)\s*[:\-]\s*(.+?)\s*$",
)

_HEADER_ONLY_PATTERN = re.compile(
    r"^\s*(?:Buyer(?:\s*\(if\s+not\s+consignee\))?|Consignee(?:\s+Buyer(?:\s*\(if\s+not\s+consignee\))?)?|Bill\s+To|Sold\s+To|Billed\s+To|Customer|Importer)\s*:?\s*$",
    re.IGNORECASE,
)

_STOP_HEADERS = re.compile(
    r"^(?:buyer|consignee|method\s+of\s+dispatch|type\s+of\s+shipment|vessel|port|terms|country|date|invoice|product|description|bank|marine|letter\s+of\s+credit)\b",
    re.IGNORECASE,
)


def _clean_buyer_name(value: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", value).strip(" |:;,-_")
    cleaned = re.split(
        r"\s{2,}(?:Buyer\s*\(|Invoice|Date|Terms|Method|Ship\s+To|Vessel)\b",
        cleaned,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" |:;,-_")
    if len(cleaned) < 2:
        return None
    if not any(ch.isalpha() for ch in cleaned):
        return None
    if _STOP_HEADERS.match(cleaned):
        return None
    return cleaned


def extract_buyer(text: str | None) -> str | None:
    """Extract the buyer/consignee/bill-to name, or None if not available."""
    if not text or not text.strip():
        return None

    lines = text.splitlines()

    # Pass 1: explicit inline "Label: Value" patterns.
    for line in lines:
        for pattern in _INLINE_PATTERNS:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                raw_val = match.group(1)
                if re.search(r"if\s+not\s+consignee", raw_val, re.IGNORECASE):
                    continue
                cleaned = _clean_buyer_name(raw_val)
                if cleaned:
                    return cleaned

    # Pass 2: label alone on a line with the buyer name on the following non-empty line.
    for idx, line in enumerate(lines):
        if _HEADER_ONLY_PATTERN.match(line):
            for offset in (1, 2):
                if idx + offset >= len(lines):
                    break
                candidate = lines[idx + offset].strip()
                if not candidate:
                    continue
                cleaned = _clean_buyer_name(candidate)
                if cleaned:
                    return cleaned

    return None
