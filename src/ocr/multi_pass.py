"""Multi-pass OCR accuracy engine that selects the strongest preprocessing + PSM combo.

For noisy, bordered, skewed, or low-resolution invoices, no single preprocessing
filter always wins. This module runs a small curated set of local passes (or a
single fast pass) and picks the winner using an objective quality score combining:
- Tesseract word-level confidence & high-confidence word count
- Extracted structured invoice field coverage (without inventing values)
- Arithmetic consistency bonus (line items & totals reconciling)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.extraction.extract_invoice import extract_invoice_data
from src.ocr.text_extractor import extract_invoice_text_details
from src.preprocessing.pipeline import estimate_image_quality, preprocess_image
from src.utils.file_handler import get_logger

logger = get_logger(__name__)

_KEY_SCORE_FIELDS = (
    "invoice_number",
    "supplier",
    "buyer",
    "invoice_date",
    "currency",
    "subtotal",
    "tax",
    "shipping_cost",
    "grand_total",
    "payment_terms",
)


def _score_candidate(
    ocr_details: dict[str, Any],
    invoice_data: dict[str, Any],
) -> float:
    """Compute a transparent heuristic score ranking OCR candidates for invoices."""
    avg_conf = float(ocr_details.get("avg_confidence") or 0.0)
    word_count = int(ocr_details.get("word_count") or 0)
    low_conf_count = len(ocr_details.get("low_confidence_words") or [])
    high_conf_words = max(0, word_count - low_conf_count)

    # Reward real high-confidence words (capped to prevent noisy spam from dominating).
    score = min(high_conf_words, 260) * 0.22 + avg_conf * 0.55

    # Reward genuine structured invoice fields extracted.
    fields_found = sum(1 for field in _KEY_SCORE_FIELDS if invoice_data.get(field) not in (None, ""))
    required_found = sum(
        1
        for field in ("invoice_number", "supplier", "invoice_date", "currency", "grand_total")
        if invoice_data.get(field) not in (None, "")
    )
    score += fields_found * 6.0 + required_found * 8.0

    # Reward valid line items and clean validation.
    line_items = invoice_data.get("line_items") or []
    score += min(len(line_items), 8) * 5.0
    if not invoice_data.get("needs_review"):
        score += 18.0
    elif invoice_data.get("grand_total") is not None:
        score += 4.0

    return round(score, 2)


def _choose_candidate_configs(
    image: np.ndarray,
    preferred_mode: str = "auto",
    preferred_psm: int = 6,
) -> list[tuple[str, int, int]]:
    """Build a focused list of (preprocessing_mode, psm, min_width) candidates."""
    metrics = estimate_image_quality(image)
    candidates: list[tuple[str, int, int]] = []

    def add(mode: str, psm: int, min_width: int = 1800) -> None:
        key = (mode, psm, min_width)
        if key not in candidates:
            candidates.append(key)

    if preferred_mode != "auto":
        add(preferred_mode, preferred_psm, 1800)

    if metrics.is_noisy or metrics.has_uneven_lighting:
        add("noisy_scan", 6, 2000)
        add("shadow_removal", 6, 2000)
        add("border_suppressed", 6, 2000)
        add("auto", 4, 2000)
    else:
        add("auto", preferred_psm, 1800)
        add("shadow_removal", 6, 2000)
        add("border_suppressed", 6, 2000)
        add("enhanced_grayscale", 6, 2000)

    # Cap at 4 passes to stay responsive on a typical 16 GB laptop.
    return candidates[:4]


def run_best_ocr(
    image: np.ndarray,
    lang: str = "eng",
    preferred_mode: str = "auto",
    preferred_psm: int = 6,
    strategy: str = "high_accuracy",
) -> dict[str, Any]:
    """Run single-pass or multi-pass OCR and return the highest-scoring result.

    Args:
        image: Raw BGR/grayscale page image.
        lang: Tesseract language code.
        preferred_mode: Preprocessing mode (used directly in ``'fast'`` mode, or first in ensemble).
        preferred_psm: Preferred Tesseract PSM mode.
        strategy: ``'high_accuracy'`` (multi-pass ensemble) or ``'fast'`` (single pass).

    Returns:
        Dictionary containing ``processed_image``, ``metadata``, ``ocr_details``,
        ``invoice_data``, ``winning_config``, and ``candidates`` benchmark list.
    """
    if strategy == "fast":
        configs = [(preferred_mode, preferred_psm, 1800)]
    else:
        configs = _choose_candidate_configs(
            image, preferred_mode=preferred_mode, preferred_psm=preferred_psm
        )

    best_result: dict[str, Any] | None = None
    candidate_summaries: list[dict[str, Any]] = []

    for mode, psm, min_width in configs:
        processed, metadata = preprocess_image(image, mode=mode, min_width=min_width)
        ocr_details = extract_invoice_text_details(processed, lang=lang, psm=psm)
        invoice_data = extract_invoice_data(
            ocr_details["text"],
            ocr_confidence=ocr_details["avg_confidence"],
        )
        score = _score_candidate(ocr_details, invoice_data)
        fields_found = sum(
            1 for field in _KEY_SCORE_FIELDS if invoice_data.get(field) not in (None, "")
        )

        summary = {
            "mode": mode,
            "psm": psm,
            "min_width": min_width,
            "score": score,
            "avg_confidence": ocr_details["avg_confidence"],
            "word_count": ocr_details["word_count"],
            "fields_found": fields_found,
            "line_items_found": len(invoice_data.get("line_items") or []),
            "steps_applied": metadata["steps_applied"],
            "winner": False,
        }
        candidate_summaries.append(summary)

        logger.info(
            "Candidate mode=%s psm=%d min_w=%d -> score=%.2f conf=%s words=%d fields=%d items=%d",
            mode,
            psm,
            min_width,
            score,
            f"{ocr_details['avg_confidence']:.1f}%" if ocr_details["avg_confidence"] is not None else "N/A",
            ocr_details["word_count"],
            fields_found,
            len(invoice_data.get("line_items") or []),
        )

        if best_result is None or score > best_result["score"]:
            best_result = {
                "score": score,
                "processed_image": processed,
                "metadata": metadata,
                "ocr_details": ocr_details,
                "invoice_data": invoice_data,
                "winning_config": {
                    "mode": mode,
                    "psm": psm,
                    "min_width": min_width,
                    "score": score,
                    "source": "tesseract_multi_pass" if len(configs) > 1 else "tesseract_single_pass",
                },
            }

    assert best_result is not None
    # Flag the highest-scoring candidate for transparent UI display.
    best_idx = max(range(len(candidate_summaries)), key=lambda i: candidate_summaries[i]["score"])
    candidate_summaries[best_idx]["winner"] = True
    best_result["candidates"] = candidate_summaries
    return best_result
