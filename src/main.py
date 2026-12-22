"""Command-line entry point for the DocuScan AI OCR and extraction pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.extraction.extract_invoice import extract_invoice_data
from src.ocr.multi_pass import run_best_ocr
from src.preprocessing.image_loader import extract_pdf_text_pages, load_document_pages
from src.preprocessing.pipeline import PREPROCESSING_MODES
from src.utils.file_handler import get_logger, sanitize_filename, save_json, save_text

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "samples" / "sample_invoice.png"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TEXT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "extracted_text"
JSON_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "json"


def process_document(
    input_path: str | Path,
    mode: str = "auto",
    lang: str = "eng",
    psm: int = 6,
    strategy: str = "high_accuracy",
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run validation, direct PDF text or multi-pass OCR, and structured extraction."""
    doc_path = Path(input_path)
    safe_stem = sanitize_filename(doc_path.name)

    # Prefer embedded selectable text on digital PDFs (zero OCR noise).
    if doc_path.suffix.lower() == ".pdf":
        embedded_pages = extract_pdf_text_pages(doc_path.read_bytes(), max_pages=10)
        combined_embedded = "\n\n".join(t for t in embedded_pages if t).strip()
        if embedded_pages and len(combined_embedded) / len(embedded_pages) >= 40:
            invoice_data = extract_invoice_data(combined_embedded, ocr_confidence=99.0)
            if save_outputs:
                save_text(combined_embedded, TEXT_OUTPUT_DIR / f"{safe_stem}.txt")
                save_json(invoice_data, JSON_OUTPUT_DIR / f"{safe_stem}.json")
            return {
                "source_file": str(doc_path),
                "source_method": "pdf_text_layer",
                "pages_processed": len(embedded_pages),
                "extracted_text": combined_embedded,
                "invoice_data": invoice_data,
            }

    pages = load_document_pages(doc_path)
    page_texts: list[str] = []
    confidences: list[float] = []
    all_steps: list[list[str]] = []

    for index, page_image in enumerate(pages, start=1):
        best = run_best_ocr(
            page_image,
            lang=lang,
            preferred_mode=mode,
            preferred_psm=psm,
            strategy=strategy,
        )
        ocr_details = best["ocr_details"]
        page_texts.append(ocr_details["text"])
        all_steps.append(list(best["metadata"]["steps_applied"]))
        if ocr_details["avg_confidence"] is not None:
            confidences.append(float(ocr_details["avg_confidence"]))

        if save_outputs:
            import cv2

            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            out_img_path = PROCESSED_DIR / f"{safe_stem}_page{index}_processed.png"
            ok, buf = cv2.imencode(".png", best["processed_image"])
            if ok:
                out_img_path.write_bytes(buf.tobytes())

    combined_text = "\n\n".join(page_texts).strip()
    avg_confidence = (
        round(sum(confidences) / len(confidences), 2) if confidences else None
    )

    invoice_data = extract_invoice_data(combined_text, ocr_confidence=avg_confidence)

    if save_outputs:
        save_text(combined_text, TEXT_OUTPUT_DIR / f"{safe_stem}.txt")
        save_json(invoice_data, JSON_OUTPUT_DIR / f"{safe_stem}.json")

    return {
        "source_file": str(doc_path),
        "source_method": "tesseract_multi_pass" if strategy == "high_accuracy" else "tesseract_single_pass",
        "pages_processed": len(pages),
        "preprocessing_steps": all_steps,
        "extracted_text": combined_text,
        "invoice_data": invoice_data,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for running DocuScan AI from PowerShell or bash."""
    parser = argparse.ArgumentParser(
        description="DocuScan AI: local OCR and structured commercial invoice extraction."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Path to a PNG, JPG, JPEG, or PDF invoice.",
    )
    parser.add_argument(
        "--strategy",
        choices=("high_accuracy", "fast"),
        default="high_accuracy",
        help="OCR strategy: multi-pass best-of-N or fast single pass (default: high_accuracy).",
    )
    parser.add_argument(
        "--mode",
        choices=PREPROCESSING_MODES,
        default="auto",
        help="Image preprocessing mode (default: auto).",
    )
    parser.add_argument(
        "--psm",
        type=int,
        default=6,
        help="Tesseract page segmentation mode (default: 6).",
    )
    parser.add_argument(
        "--lang",
        default="eng",
        help="Tesseract OCR language code (default: eng).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run without writing processed images or outputs to disk.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute the DocuScan AI CLI pipeline."""
    args = parse_args()
    result = process_document(
        input_path=args.input_path,
        mode=args.mode,
        lang=args.lang,
        psm=args.psm,
        strategy=args.strategy,
        save_outputs=not args.no_save,
    )

    print("\n=== EXTRACTED INVOICE TEXT ===\n")
    print(result["extracted_text"] or "(No text detected)")

    print("\n=== STRUCTURED INVOICE JSON ===\n")
    print(json.dumps(result["invoice_data"], indent=2, ensure_ascii=False))
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
