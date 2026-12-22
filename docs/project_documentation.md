# DocuScan AI — Technical Documentation

## 1. Architecture Overview

DocuScan AI now runs as a local **Starlette + Uvicorn web application** (`web/server.py` + `web/static/`) backed by a modular Computer Vision, OCR, and extraction pipeline (`src/`).

Processing flow:
1. **Validation**: Extension allowlist (`.png`, `.jpg`, `.jpeg`, `.pdf`), 15 MB size limit, and magic-byte verification.
2. **Digital PDF Shortcut**: Checks `pypdfium2` embedded text first. If selectable text exists (`>= 40 chars/page`), skips OCR completely for near-100% accuracy.
3. **Noise-Resilient Multi-Pass OCR** (images & scanned PDFs):
   - Estimates resolution, brightness, contrast, blur, high-frequency noise (`estimate_noise_sigma`), background lighting variance (`background_std`), and skew angle (`detect_skew_angle` after illumination normalization).
   - Evaluates up to 4 targeted passes (`auto`, `shadow_removal`, `noisy_scan`, `border_suppressed`, `enhanced_grayscale`) in `src/ocr/multi_pass.py`.
   - Ranks candidates transparently using word confidence, high-confidence word count, valid extracted fields, line items, and arithmetic reconciliation.
4. **Extraction & Validation**: Regex + layout-aware extractors return `null` for missing fields (never fabricated). `validate_invoice_data()` flags missing fields, low OCR confidence (`< 70%`), negative amounts, and arithmetic mismatches.
5. **Human-in-the-Loop Web UI**: Side-by-side original vs. winning preprocessed preview, benchmark table showing every OCR pass, editable invoice fields, editable line-item table, live re-validation (`POST /api/validate`), and JSON / `.txt` downloads.

---

## 2. Key Computer Vision Lessons Learned

1. **Illumination normalization (`gray / blur(gray)`) beats adaptive thresholding on noisy shadowed scans**: On a diagonally shadowed, grainy, 3.5°-tilted invoice, `shadow_removal` achieved **92.7% confidence and 8/8 exact fields + 2/2 line items**, compared to **44.3%** with adaptive thresholding.
2. **Aggressive HSV saturation masking hurts anti-aliased text**: Masking `sat > 70` eroded slight color fringes on dark letters and crashed confidence from **77.5% → 39.1%**. Raising the mask to vivid colors only (`sat > 150 & val > 120`) eliminated that degradation.
3. **Normalize lighting before skew detection**: Dark shadows cause Otsu thresholding to merge text into a dark blob, hiding text orientation. Calling `normalize_illumination()` inside `detect_skew_angle()` keeps tilt detection reliable on shadowed photos.
4. **Non-Local Means (`fastNlMeansDenoising`) preserves thin text strokes** far better than median blur for grainy/noisy scans.
5. **Digital PDFs should never go through OCR unnecessarily**: Reading the embedded PDF text layer via `pypdfium2` avoids every character-recognition error on electronically generated invoices.

---

## 3. REST API Endpoints (`web/server.py`)

- `GET /` — Web UI (`web/static/index.html`)
- `GET /api/health` — Tesseract status, preprocessing modes, PSM options, max upload size
- `POST /api/process` — Process uploaded file or sample invoice (`strategy`, `mode`, `psm`, `lang`)
- `POST /api/validate` — Live re-validation for edited fields and line items
- `POST /api/save` — Explicitly persist extracted text and JSON to `outputs/` (opt-in only)
