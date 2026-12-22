"""Tests for Tesseract OCR integration using synthetic images."""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np
import pytest
import pytesseract

from src.ocr.tesseract_engine import (
    TESSERACT_CMD,
    build_tesseract_config,
    extract_text,
    extract_text_with_confidence,
    verify_tesseract_installed,
)
from src.ocr.text_extractor import extract_invoice_text, extract_invoice_text_details


def _make_synthetic_invoice_image() -> np.ndarray:
    """Draw a high-contrast synthetic invoice image so OCR tests need no real files."""
    img = np.full((520, 1100, 3), 255, dtype=np.uint8)
    lines = [
        "COMMERCIAL INVOICE",
        "Invoice No: INV-2026-042",
        "Supplier: Horizon Tech Supply",
        "Buyer: Atlas Builders Ltd",
        "Date: 2026-05-15",
        "Currency: USD",
        "Grand Total: 1500.00",
    ]
    y = 70
    for line in lines:
        cv2.putText(img, line, (45, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        y += 62
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def test_build_tesseract_config() -> None:
    assert build_tesseract_config(psm=6, oem=3) == "--oem 3 --psm 6"
    assert build_tesseract_config(psm=3, oem=1, extra_config="--dpi 300") == "--oem 1 --psm 3 --dpi 300"


def test_extract_text_rejects_empty_image() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_text(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        extract_text_with_confidence(np.array([], dtype=np.uint8))


def test_extract_text_missing_tesseract_raises_helpful_error() -> None:
    synth = _make_synthetic_invoice_image()
    with patch("src.ocr.tesseract_engine.verify_tesseract_installed", return_value=TESSERACT_CMD):
        with patch(
            "src.ocr.tesseract_engine.pytesseract.image_to_string",
            side_effect=pytesseract.TesseractNotFoundError(),
        ):
            with pytest.raises(FileNotFoundError, match="Tesseract executable"):
                extract_text(synth)


@pytest.mark.skipif(not TESSERACT_CMD.exists(), reason="Local Tesseract OCR is not installed.")
def test_ocr_integration_on_synthetic_invoice() -> None:
    verify_tesseract_installed()
    synth = _make_synthetic_invoice_image()

    raw_text = extract_invoice_text(synth, psm=6)
    assert "INVOICE" in raw_text.upper()
    assert "INV-2026-042" in raw_text or "2026" in raw_text

    details = extract_invoice_text_details(synth, psm=6)
    assert details["word_count"] >= 8
    assert details["avg_confidence"] is not None
    assert details["avg_confidence"] > 50.0
    assert details["config"] == "--oem 3 --psm 6"
