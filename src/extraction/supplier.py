"""Supplier / exporter / vendor name extraction."""

from __future__ import annotations

import re

_INLINE_PATTERNS: tuple[str, ...] = (
    r"^\s*(?:Supplier|Seller|Vendor|Exporter|Company|Billed\s+By|Issued\s+By)\s*[:\-]\s*(.+?)\s*$",
    r"^\s*From\s*[:\-]\s*(.+?)\s*$",
)

_HEADER_ONLY_PATTERN = re.compile(
    r"^\s*(?:Supplier|Seller|Vendor|Exporter|Billed\s+By|Issued\s+By)(?:\s+Name)?(?:\s*[:\-]|\s+[A-Za-z|]{1,3})?\s*$",
    re.IGNORECASE,
)

_STOP_HEADERS = re.compile(
    r"^(?:invoice|bill\s+of\s+lading|pages?|date|consignee|buyer|reference|method|terms|bank|description|product|total)\b",
    re.IGNORECASE,
)


def _clean_party_name(value: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", value).strip(" |:;,-_")
    # Trim accidental second-column labels pasted onto the same line by OCR.
    cleaned = re.split(
        r"\s{2,}(?:Invoice|Bill\s+of\s+Lading|Date|Pages?|Reference|Consignee|Buyer)\b",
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


def extract_supplier(text: str | None) -> str | None:
    """Extract the supplier/seller/exporter name, or None if not found."""
    if not text or not text.strip():
        return None

    lines = text.splitlines()

    # Pass 1: explicit inline "Label: Value" patterns.
    for line in lines:
        for pattern in _INLINE_PATTERNS:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                cleaned = _clean_party_name(match.group(1))
                if cleaned:
                    return cleaned

    # Pass 2: label alone on a line with the company name on the next non-empty line.
    for idx, line in enumerate(lines):
        if _HEADER_ONLY_PATTERN.match(line):
            for offset in (1, 2):
                if idx + offset >= len(lines):
                    break
                candidate = lines[idx + offset].strip()
                if not candidate:
                    continue
                cleaned = _clean_party_name(candidate)
                if cleaned:
                    return cleaned

    # Pass 3: search anywhere in text for Supplier/Seller/Company/Exporter: Value.
    fallback_pattern = re.compile(
        r"(?:Supplier|Seller|Vendor|Exporter|Company)\s*[:\-]\s*([^\n]+)",
        re.IGNORECASE,
    )
    match = fallback_pattern.search(text)
    if match:
        return _clean_party_name(match.group(1))

    return None
