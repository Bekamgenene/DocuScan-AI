"""Invoice date extraction and ISO-8601 normalization."""

from __future__ import annotations

import re
from datetime import datetime

_MONTH_NAMES = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

_DATE_PATTERNS: tuple[str, ...] = (
    r"\b(\d{4}[-/]\d{2}[-/]\d{2})\b",
    rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_NAMES},?\s+\d{{4}})\b",
    rf"\b({_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}})\b",
    r"\b(\d{2}/\d{2}/\d{4})\b",
    r"\b(\d{2}-\d{2}-\d{4})\b",
)

_PRIORITY_LABEL_PATTERN = re.compile(
    r"(?:Invoice\s+Date|Date\s+of\s+Issue|Invoice\s+Number\s*(?:&|and)\s*Date|Issued\s+On|Bill\s+Date|Date\s*[:\-])",
    re.IGNORECASE,
)

_SECONDARY_DATE_LABEL = re.compile(
    r"(?:Date\s+of\s+Departure|Due\s+Date|Ship\s+Date|Delivery\s+Date)",
    re.IGNORECASE,
)

_PARSE_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d %Y",
    "%b %d %Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
)


def normalize_date(raw_date: str) -> str | None:
    """Normalize a matched date string to ISO format (YYYY-MM-DD) when valid."""
    cleaned = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", raw_date.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.replace(",", "")
    cleaned = re.sub(r"\s+", " ", cleaned)

    for fmt in _PARSE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            if 1990 <= dt.year <= 2100:
                return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return None


def _find_first_date(snippet: str) -> str | None:
    for pattern in _DATE_PATTERNS:
        for match in re.finditer(pattern, snippet, re.IGNORECASE):
            normalized = normalize_date(match.group(1))
            if normalized:
                return normalized
    return None


def extract_date(text: str | None) -> str | None:
    """Extract and normalize the invoice date from raw OCR text."""
    if not text or not text.strip():
        return None

    lines = text.splitlines()

    # Pass 1: inspect lines explicitly labeled as invoice/issue date (and the next line).
    for idx, line in enumerate(lines):
        if _SECONDARY_DATE_LABEL.search(line) and not re.search(r"Invoice\s+Date|Date\s+of\s+Issue", line, re.IGNORECASE):
            continue
        if _PRIORITY_LABEL_PATTERN.search(line):
            found = _find_first_date(line)
            if found:
                return found
            if idx + 1 < len(lines):
                found = _find_first_date(lines[idx + 1])
                if found:
                    return found

    # Pass 2: scan non-secondary lines for any valid date.
    for line in lines:
        if _SECONDARY_DATE_LABEL.search(line):
            continue
        found = _find_first_date(line)
        if found:
            return found

    # Pass 3: final fallback across entire text.
    return _find_first_date(text)
