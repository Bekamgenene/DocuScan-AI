"""Starlette + Uvicorn web server for DocuScan AI (replaces Streamlit)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from src.extraction.extract_invoice import extract_invoice_data
from src.extraction.validation import validate_invoice_data
from src.ocr.multi_pass import run_best_ocr
from src.ocr.tesseract_engine import PSM_OPTIONS, verify_tesseract_installed
from src.preprocessing.image_loader import (
    extract_pdf_text_pages,
    load_document_pages_from_bytes,
)
from src.preprocessing.pipeline import PREPROCESSING_MODES, preprocess_image
from src.utils.export import invoice_to_csv
from src.utils.file_handler import (
    DEFAULT_MAX_FILE_SIZE_MB,
    get_logger,
    sanitize_filename,
    save_json,
    save_text,
    validate_file_bytes,
)

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_INVOICE_PATH = PROJECT_ROOT / "data" / "samples" / "sample_invoice.png"
OUTPUT_TEXT_DIR = PROJECT_ROOT / "outputs" / "extracted_text"
OUTPUT_JSON_DIR = PROJECT_ROOT / "outputs" / "json"


def _encode_image_data_url(image: np.ndarray, max_preview_width: int = 1200) -> str:
    """Encode an OpenCV image as a PNG base64 data URL (resized for snappy UI preview)."""
    h, w = image.shape[:2]
    preview = image
    if w > max_preview_width:
        scale = max_preview_width / float(w)
        preview = cv2.resize(
            image,
            (max_preview_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".png", preview)
    if not ok:
        raise ValueError("Could not encode image preview.")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _process_document_bytes(
    data: bytes,
    filename: str,
    strategy: str = "high_accuracy",
    preferred_mode: str = "auto",
    preferred_psm: int = 6,
    lang: str = "eng",
) -> dict[str, Any]:
    """Run validation, PDF text-layer shortcut or multi-pass OCR, and extraction."""
    suffix = validate_file_bytes(data, filename)
    original_pages = load_document_pages_from_bytes(
        data, filename, pdf_scale=3.0 if suffix == ".pdf" else 3.0
    )

    # Shortcut for digital PDFs: embedded text is exact and free of OCR noise.
    if suffix == ".pdf":
        embedded_pages = extract_pdf_text_pages(data, max_pages=10)
        combined_embedded = "\n\n".join(t for t in embedded_pages if t).strip()
        avg_chars_per_page = (
            len(combined_embedded) / max(1, len(embedded_pages)) if embedded_pages else 0
        )
        if avg_chars_per_page >= 40:
            logger.info(
                "Using embedded PDF text layer (%d chars across %d pages)",
                len(combined_embedded),
                len(embedded_pages),
            )
            invoice_data = extract_invoice_data(combined_embedded, ocr_confidence=99.0)
            previews = [_encode_image_data_url(p) for p in original_pages]
            return {
                "filename": filename,
                "source_method": "pdf_text_layer",
                "pages_processed": len(original_pages),
                "extracted_text": combined_embedded,
                "avg_confidence": 99.0,
                "low_confidence_words": [],
                "winning_config": {
                    "mode": "embedded_pdf_text",
                    "psm": None,
                    "min_width": None,
                    "score": 100.0,
                    "source": "pdf_text_layer",
                },
                "candidates": [
                    {
                        "mode": "embedded_pdf_text",
                        "psm": "-",
                        "min_width": "-",
                        "score": 100.0,
                        "avg_confidence": 99.0,
                        "word_count": len(combined_embedded.split()),
                        "fields_found": sum(
                            1
                            for k in (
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
                            if invoice_data.get(k) not in (None, "")
                        ),
                        "line_items_found": len(invoice_data.get("line_items") or []),
                        "steps_applied": ["direct_pdf_text_extraction (zero OCR noise)"],
                        "winner": True,
                    }
                ],
                "page_previews": [
                    {
                        "page": idx + 1,
                        "original": previews[idx],
                        "processed": previews[idx],
                        "metadata": {
                            "mode": "embedded_pdf_text",
                            "steps_applied": ["direct_pdf_text_extraction"],
                        },
                    }
                    for idx in range(len(original_pages))
                ],
                "invoice_data": invoice_data,
            }

    # Image or scanned PDF path: run multi-pass best-of-N OCR (or fast single pass).
    page_texts: list[str] = []
    confidences: list[float] = []
    low_conf_words: list[dict[str, Any]] = []
    page_previews: list[dict[str, Any]] = []
    all_candidates: list[dict[str, Any]] = []
    winning_config: dict[str, Any] = {}

    for idx, page_img in enumerate(original_pages, start=1):
        best = run_best_ocr(
            page_img,
            lang=lang,
            preferred_mode=preferred_mode,
            preferred_psm=preferred_psm,
            strategy=strategy,
        )
        ocr_details = best["ocr_details"]
        page_texts.append(ocr_details["text"])
        if ocr_details["avg_confidence"] is not None:
            confidences.append(float(ocr_details["avg_confidence"]))
        low_conf_words.extend(ocr_details["low_confidence_words"])

        page_previews.append(
            {
                "page": idx,
                "original": _encode_image_data_url(page_img),
                "processed": _encode_image_data_url(best["processed_image"]),
                "metadata": best["metadata"],
            }
        )
        if idx == 1:
            winning_config = best["winning_config"]
            all_candidates = best["candidates"]

    combined_text = "\n\n".join(page_texts).strip()
    avg_confidence = (
        round(sum(confidences) / len(confidences), 2) if confidences else None
    )
    invoice_data = extract_invoice_data(combined_text, ocr_confidence=avg_confidence)

    return {
        "filename": filename,
        "source_method": winning_config.get("source", "tesseract_single_pass"),
        "pages_processed": len(original_pages),
        "extracted_text": combined_text,
        "avg_confidence": avg_confidence,
        "low_confidence_words": low_conf_words[:80],
        "winning_config": winning_config,
        "candidates": all_candidates,
        "page_previews": page_previews,
        "invoice_data": invoice_data,
    }


async def index(_: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


async def api_health(_: Request) -> JSONResponse:
    tesseract_ok = False
    tesseract_path = None
    tesseract_error = None
    try:
        tesseract_path = str(verify_tesseract_installed())
        tesseract_ok = True
    except FileNotFoundError as exc:
        tesseract_error = str(exc)

    return JSONResponse(
        {
            "status": "ok",
            "tesseract_ok": tesseract_ok,
            "tesseract_path": tesseract_path,
            "tesseract_error": tesseract_error,
            "sample_available": SAMPLE_INVOICE_PATH.exists(),
            "max_file_size_mb": DEFAULT_MAX_FILE_SIZE_MB,
            "preprocessing_modes": list(PREPROCESSING_MODES),
            "psm_options": {str(k): v for k, v in PSM_OPTIONS.items()},
        }
    )


async def api_process(request: Request) -> JSONResponse:
    try:
        form = await request.form()
        use_sample = str(form.get("use_sample", "false")).lower() == "true"
        strategy = str(form.get("strategy", "high_accuracy")).lower()
        if strategy not in {"high_accuracy", "fast"}:
            strategy = "high_accuracy"

        preferred_mode = str(form.get("mode", "auto")).lower()
        if preferred_mode not in PREPROCESSING_MODES:
            preferred_mode = "auto"

        try:
            preferred_psm = int(form.get("psm", 6))
        except (TypeError, ValueError):
            preferred_psm = 6

        lang = str(form.get("lang", "eng")).strip() or "eng"

        if use_sample:
            if not SAMPLE_INVOICE_PATH.exists():
                return JSONResponse(
                    {"error": "Sample invoice image not found."}, status_code=404
                )
            data = SAMPLE_INVOICE_PATH.read_bytes()
            filename = SAMPLE_INVOICE_PATH.name
        else:
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse(
                    {"error": "Please upload a PNG, JPG, JPEG, or PDF file."},
                    status_code=400,
                )
            data = await upload.read()
            filename = getattr(upload, "filename", "document.png") or "document.png"

        result = _process_document_bytes(
            data=data,
            filename=filename,
            strategy=strategy,
            preferred_mode=preferred_mode,
            preferred_psm=preferred_psm,
            lang=lang,
        )
        return JSONResponse(result)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        logger.exception("Unexpected error processing document")
        return JSONResponse({"error": f"Processing failed: {exc}"}, status_code=500)


async def api_validate(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        invoice_data = payload.get("invoice_data") or {}
        ocr_confidence = payload.get("ocr_confidence")
        if ocr_confidence is not None:
            ocr_confidence = float(ocr_confidence)
        report = validate_invoice_data(invoice_data, ocr_confidence=ocr_confidence)
        return JSONResponse(report)
    except Exception as exc:
        return JSONResponse({"error": f"Invalid validation request: {exc}"}, status_code=400)


async def api_save(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        filename = str(payload.get("filename") or "invoice")
        extracted_text = str(payload.get("extracted_text") or "")
        invoice_data = payload.get("invoice_data")
        if not isinstance(invoice_data, dict):
            return JSONResponse({"error": "invoice_data must be a JSON object."}, status_code=400)

        safe_stem = sanitize_filename(filename)
        txt_path = save_text(extracted_text, OUTPUT_TEXT_DIR / f"{safe_stem}.txt")
        json_path = save_json(invoice_data, OUTPUT_JSON_DIR / f"{safe_stem}.json")
        return JSONResponse(
            {
                "saved": True,
                "text_path": str(txt_path),
                "json_path": str(json_path),
            }
        )
    except Exception as exc:
        logger.exception("Failed saving outputs")
        return JSONResponse({"error": f"Could not save files: {exc}"}, status_code=500)


async def api_export_csv(request: Request) -> Response:
    try:
        payload = await request.json()
        invoice_data = payload.get("invoice_data")
        if not isinstance(invoice_data, dict):
            return JSONResponse({"error": "invoice_data must be a JSON object."}, status_code=400)
        safe_stem = sanitize_filename(str(payload.get("filename") or "invoice"))
        csv_text = invoice_to_csv(invoice_data)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}.csv"'},
        )
    except Exception as exc:
        return JSONResponse({"error": f"CSV export failed: {exc}"}, status_code=400)


routes = [
    Route("/", endpoint=index, methods=["GET"]),
    Route("/api/health", endpoint=api_health, methods=["GET"]),
    Route("/api/process", endpoint=api_process, methods=["POST"]),
    Route("/api/validate", endpoint=api_validate, methods=["POST"]),
    Route("/api/export/csv", endpoint=api_export_csv, methods=["POST"]),
    Route("/api/save", endpoint=api_save, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=str(STATIC_DIR)), name="static"),
]

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def main() -> None:
    """Start the DocuScan AI web server using HOST/PORT env vars when deployed."""
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    print(f"\nStarting DocuScan AI Web App at http://{host}:{port}\n")
    uvicorn.run("web.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
