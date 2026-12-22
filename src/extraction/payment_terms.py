"""Payment terms extraction for commercial invoices."""

from __future__ import annotations

import re

_INLINE_PATTERNS: tuple[str, ...] = (
    r"^\s*(?:Terms\s*(?:/|and)\s*Method\s+of\s+Payment|Payment\s+Terms|Terms\s+of\s+Payment|Method\s+of\s+Payment)\s*[:\-]?\s*(.+?)\s*$",
)

_HEADER_ONLY_PATTERN = re.compile(
    r"^\s*(?:Terms\s*(?:/|and)\s*Method\s+of\s+Payment|Payment\s+Terms|Terms\s+of\s+Payment)\s*:?\s*$",
    re.IGNORECASE,
)

_COMMON_TERMS_PATTERN = re.compile(
    r"\b(Net\s+\d{1,3}(?:\s+days?)?|Due\s+on\s+receipt|Cash\s+in\s+advance|Letter\s+of\s+Credit|"
    r"\d{1,3}%\s*(?:deposit|advance)[^.\n]{0,60})\b",
    re.IGNORECASE,
)


def _clean_terms(value: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", value).strip(" |:;,-_")
    if len(cleaned) < 3 or not any(ch.isalpha() for ch in cleaned):
        return None
    if re.match(r"^(?:port|product|description|marine|letter\s+of\s+credit\s+no|na|n/a)\b", cleaned, re.IGNORECASE):
        return None
    return cleaned


def extract_payment_terms(text: str | None) -> str | None:
    """Extract payment terms from raw OCR text, or None if unavailable."""
    if not text or not text.strip():
        return None

    lines = text.splitlines()

    for idx, line in enumerate(lines):
        if _HEADER_ONLY_PATTERN.match(line):
            for offset in (1, 2):
                if idx + offset >= len(lines):
                    break
                cleaned = _clean_terms(lines[idx + offset])
                if cleaned:
                    return cleaned

        for pattern in _INLINE_PATTERNS:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                candidate = match.group(1)
                cleaned = _clean_terms(candidate)
                if cleaned:
                    return cleaned

    common_match = _COMMON_TERMS_PATTERN.search(text)
    if common_match:
        return _clean_terms(common_match.group(1))

    return None
