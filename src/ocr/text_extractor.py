"""High-level invoice text extraction helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.ocr.tesseract_engine import extract_text, extract_text_with_confidence
from src.utils.file_handler import get_logger

logger = get_logger(__name__)


def extract_invoice_text(
    image: np.ndarray,
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    extra_config: str = "",
) -> str:
    """Extract raw text from an invoice image."""
    text = extract_text(image, lang=lang, psm=psm, oem=oem, extra_config=extra_config)

    if not text.strip():
        logger.warning("No text detected in image.")
    else:
        logger.info("Extracted %d characters of text.", len(text))

    return text


def extract_invoice_text_details(
    image: np.ndarray,
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    extra_config: str = "",
) -> dict[str, Any]:
    """Extract raw text plus word-level OCR confidence statistics."""
    details = extract_text_with_confidence(
        image, lang=lang, psm=psm, oem=oem, extra_config=extra_config
    )
    if not details["text"].strip():
        logger.warning("No text detected in image.")
    return details
