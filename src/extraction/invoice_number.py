"""Invoice number extraction using regular expressions and header-line heuristics."""

from __future__ import annotations

import re

_INVALID_VALUES = frozenset(
    {
        "no",
        "num",
        "number",
        "date",
        "ref",
        "reference",
        "page",
        "pages",
        "invoice",
        "bill",
        "na",
        "n/a",
        "none",
        "lading",
    }
)

_INLINE_PATTERNS: tuple[str, ...] = (
    r"Invoice\s*(?:Number|No\.?|#)\s*(?:&|and)?\s*(?:Date)?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-\/]{2,})",
    r"Inv\.?\s*(?:Number|No\.?|#)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-\/]{2,})",
    r"Bill\s*(?:Number|No\.?|#)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-\/]{2,})",
    r"Receipt\s*(?:Number|No\.?|#)\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-\/]{2,})",
)

_HEADER_ONLY_PATTERN = re.compile(
    r"(?:Invoice\s*(?:Number|No\.?|#)|Inv\.?\s*(?:Number|No\.?|#)|Bill\s*(?:Number|No\.?|#))"
    r"(?:\s*(?:&|and)\s*Date)?\s*$",
    re.IGNORECASE,
)

_CODE_TOKEN_PATTERN = re.compile(r"\b([A-Z]{1,6}[-/][A-Z0-9][A-Z0-9\-\/]*|[A-Z]*\d{3,}[A-Z0-9\-\/]*)\b")


def _is_valid_invoice_number(candidate: str) -> bool:
    cleaned = candidate.strip(" .,:;-|#")
    if len(cleaned) < 3:
        return False
    if cleaned.lower() in _INVALID_VALUES:
        return False
    # Real invoice identifiers almost always contain at least one digit.
    if not any(ch.isdigit() for ch in cleaned):
        return False
    # Reject bare dates like 2026-12-20 or 05/05/2020.
    if re.fullmatch(r"\d{4}[-/]\d{2}[-/]\d{2}", cleaned):
        return False
    if re.fullmatch(r"\d{2}[-/]\d{2}[-/]\d{4}", cleaned):
        return False
    return True


def extract_invoice_number(text: str | None) -> str | None:
    """Extract the invoice number from raw OCR text, or None if unavailable."""
    if not text or not text.strip():
        return None

    for pattern in _INLINE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" .,:;-|#")
            if _is_valid_invoice_number(candidate):
                return candidate

    # Fallback: handle boxed headers where label is on one line and value is on the next.
    lines = [line.strip() for line in text.splitlines()]
    for idx, line in enumerate(lines):
        if _HEADER_ONLY_PATTERN.search(line):
            for offset in (1, 2):
                if idx + offset >= len(lines):
                    break
                next_line = lines[idx + offset]
                if not next_line:
                    continue
                for token_match in _CODE_TOKEN_PATTERN.finditer(next_line):
                    candidate = token_match.group(1).strip(" .,:;-|#")
                    if _is_valid_invoice_number(candidate):
                        return candidate

    return None
