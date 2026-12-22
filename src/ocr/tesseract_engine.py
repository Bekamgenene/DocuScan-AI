"""Tesseract OCR engine wrapper configured for local Windows execution."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract
from pytesseract import Output

from src.utils.file_handler import get_logger

logger = get_logger(__name__)


def _detect_tesseract_cmd() -> Path:
    """Resolve Tesseract path cross-platform (env var -> PATH -> Windows default)."""
    env_cmd = os.getenv("TESSERACT_CMD")
    if env_cmd:
        return Path(env_cmd)

    on_path = shutil.which("tesseract")
    if on_path:
        return Path(on_path)

    return Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


TESSERACT_CMD = _detect_tesseract_cmd()
pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_CMD)

PSM_OPTIONS: dict[int, str] = {
    3: "Fully automatic page segmentation (best for complex/boxed invoices)",
    4: "Single column of text of variable sizes",
    6: "Assume a single uniform block of text",
    11: "Sparse text (find as much text as possible in no particular order)",
}


def verify_tesseract_installed() -> Path:
    """Ensure the configured Tesseract executable exists and return its path."""
    configured = Path(pytesseract.pytesseract.tesseract_cmd)
    if not configured.exists():
        raise FileNotFoundError(
            f"Tesseract executable not found at '{configured}'. "
            "Install Tesseract OCR from https://github.com/UB-Mannheim/tesseract/wiki "
            "or update TESSERACT_CMD in src/ocr/tesseract_engine.py."
        )
    return configured


def build_tesseract_config(psm: int = 3, oem: int = 3, extra_config: str = "") -> str:
    """Build a safe Tesseract CLI configuration string."""
    parts = [f"--oem {oem}", f"--psm {psm}"]
    if extra_config.strip():
        parts.append(extra_config.strip())
    return " ".join(parts)


def extract_text(
    image: np.ndarray,
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    extra_config: str = "",
) -> str:
    """Extract plain text from a preprocessed invoice image using Tesseract OCR.

    Args:
        image: Preprocessed image array (grayscale, binary, or BGR).
        lang: Tesseract language code (default ``'eng'``).
        psm: Page segmentation mode (default ``3`` handles multi-column invoices well).
        oem: OCR Engine Mode (default ``3`` = automatic LSTM/legacy).
        extra_config: Optional additional Tesseract flags.

    Returns:
        Extracted text string.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    verify_tesseract_installed()
    config = build_tesseract_config(psm=psm, oem=oem, extra_config=extra_config)

    try:
        return pytesseract.image_to_string(image, lang=lang, config=config)
    except pytesseract.TesseractNotFoundError as exc:
        raise FileNotFoundError(
            f"Tesseract executable could not be executed at '{TESSERACT_CMD}'."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise RuntimeError(f"Tesseract OCR failed (lang='{lang}', config='{config}'): {exc}") from exc


def extract_text_with_confidence(
    image: np.ndarray,
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    extra_config: str = "",
    low_confidence_threshold: float = 60.0,
) -> dict[str, Any]:
    """Run Tesseract OCR and compute word-level confidence statistics.

    Returns a dictionary containing:
      - ``text``: reconstructed OCR text preserving line grouping.
      - ``avg_confidence``: mean confidence (0-100) across recognized words, or None.
      - ``word_count``: number of recognized non-empty word tokens.
      - ``low_confidence_words``: list of ``{"text", "confidence"}`` below threshold.
      - ``config``: Tesseract config string used.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    verify_tesseract_installed()
    config = build_tesseract_config(psm=psm, oem=oem, extra_config=extra_config)

    try:
        text = pytesseract.image_to_string(image, lang=lang, config=config)
        data = pytesseract.image_to_data(
            image, lang=lang, config=config, output_type=Output.DICT
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise FileNotFoundError(
            f"Tesseract executable could not be executed at '{TESSERACT_CMD}'."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise RuntimeError(f"Tesseract OCR failed (lang='{lang}', config='{config}'): {exc}") from exc

    confidences: list[float] = []
    low_conf_words: list[dict[str, Any]] = []

    tokens = data.get("text", [])
    confs = data.get("conf", [])

    for token, raw_conf in zip(tokens, confs):
        cleaned = str(token).strip()
        if not cleaned:
            continue
        try:
            conf_val = float(raw_conf)
        except (TypeError, ValueError):
            continue
        if conf_val < 0:
            continue

        confidences.append(conf_val)
        if conf_val < low_confidence_threshold:
            low_conf_words.append({"text": cleaned, "confidence": round(conf_val, 1)})

    avg_conf = round(sum(confidences) / len(confidences), 2) if confidences else None

    logger.info(
        "OCR completed: %d words, avg confidence=%s, config='%s'",
        len(confidences),
        f"{avg_conf:.1f}%" if avg_conf is not None else "N/A",
        config,
    )

    return {
        "text": text,
        "avg_confidence": avg_conf,
        "word_count": len(confidences),
        "low_confidence_words": low_conf_words,
        "config": config,
    }
