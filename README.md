# DocuScan AI

![CI](https://github.com/Bekamgenene/DocuScan-AI/actions/workflows/ci.yml/badge.svg)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-2563eb)](https://docuscan-ai-fx4u.onrender.com)

**Live Demo:** https://docuscan-ai-fx4u.onrender.com *(free Render tier — may take 30–60s to wake up on the first visit)*

**DocuScan AI** is a local-first intelligent document processing **web application** that converts scanned or digital commercial invoices (`PNG`, `JPG`, `JPEG`, `PDF`) into structured, editable, machine-readable JSON & CSV using **OpenCV**, **pypdfium2**, **Tesseract OCR**, **multi-pass accuracy selection**, and a **Starlette + Uvicorn** web interface (no Streamlit required, no paid APIs).

Built as a practical Computer Vision & OCR engineering project and as a foundation for **CostPilot** (multimodal AI and automated document understanding).

---

## Features

- **Modern Local Web App (No Streamlit)**: Responsive drag-and-drop web UI built with HTML/CSS/JS served locally by **Starlette + Uvicorn** (`http://127.0.0.1:8000`).
- **Noise-Resilient Computer Vision Pipeline**:
  - Smart DPI-oriented resizing (`min_width=1800 px`, `max_width=3200 px`).
  - **Shadow & uneven-lighting removal** via morphological background division (`normalize_illumination`).
  - **Automatic deskewing** (tilt detection runs after shadow removal so dark corners don't confuse angle estimation).
  - **Noise-adaptive denoising** using **Non-Local Means (`fastNlMeansDenoising`)** instead of destructive median blur.
  - Optional vivid stamp/border suppression and morphological table-line removal (`border_suppressed`).
- **Multi-Pass Best-of-N OCR Engine**: In **High Accuracy** mode, evaluates multiple local preprocessing passes (`auto`, `shadow_removal`, `noisy_scan`, `border_suppressed`, `enhanced_grayscale`) and automatically selects the winner using word confidence, extracted field coverage, and arithmetic reconciliation.
- **Direct PDF Text Layer Shortcut**: For digital PDFs with selectable text, reads embedded text directly via `pypdfium2` (zero OCR noise!) and falls back automatically to high-DPI OCR for scanned PDFs.
- **Commercial Invoice & Line-Item Extraction**: Extracts `invoice_number`, `supplier`, `buyer`, `invoice_date` (ISO `YYYY-MM-DD`), `currency`, `subtotal`, `tax`, `shipping_cost`, `grand_total`, `payment_terms`, and multiple line items. Missing fields are always returned as `null` — never fabricated.
- **Human-in-the-Loop Verification**: Live validation flags missing required fields, low OCR confidence (`< 70%`), negative amounts, subtotal/tax/shipping mismatches, and line-item arithmetic errors.
- **Editable Web Workspace & Exports**: Side-by-side original vs. best preprocessed previews, multi-pass benchmark diagnostics table, editable invoice fields, editable line-item table, live re-validated JSON preview, Copy buttons, and **Download JSON / CSV / Text** buttons. Uploads stay in memory unless you click **Save to outputs/**.

---

## Technologies

| Layer | Tools |
| :--- | :--- |
| Language | Python 3.11+ |
| Computer Vision | OpenCV, NumPy, Pillow |
| PDF Engine | `pypdfium2` (direct text layer + rendering, no Poppler required) |
| OCR Engine | Tesseract OCR 5.x, `pytesseract` (multi-pass ensemble) |
| Extraction & Validation | Regular Expressions (`re`), `datetime` |
| Web Backend & UI | Starlette, Uvicorn, `python-multipart`, HTML/CSS/JS |
| Testing | Pytest |

Everything runs **100% locally** with **zero paid APIs**.

---

## Windows Installation

### 1. Install Tesseract OCR
Download from: `https://github.com/UB-Mannheim/tesseract/wiki`

Default path expected by DocuScan AI:
```text
C:\Program Files\Tesseract-OCR\tesseract.exe
```

### 2. Set Up Virtual Environment (PowerShell)
```powershell
cd DocuScan-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Run

### Launch the Web Application
```powershell
.\venv\Scripts\Activate.ps1
python -m web.server
```
Then open **`http://127.0.0.1:8000`** in your browser.

### Run the CLI Pipeline
```powershell
# High-accuracy multi-pass (default)
python -m src.main data\samples\sample_invoice.png

# Fast single-pass or PDF input
python -m src.main path\to\invoice.pdf --strategy fast --mode shadow_removal --psm 6
```

### Run Automated Tests
```powershell
.\venv\Scripts\Activate.ps1
pytest -v
```

---

## Project Structure

```text
DocuScan-AI/
├── .github/workflows/ci.yml      # GitHub Actions CI (Pytest + Tesseract)
├── Dockerfile                    # Production container (Render / Docker)
├── .dockerignore
├── render.yaml                   # Render service configuration
├── LICENSE                       # MIT License
├── web/
│   ├── server.py                 # Starlette API + static file server
│   └── static/
│       ├── index.html            # Responsive single-page web UI (dark/light mode)
│       ├── styles.css            # Light & dark theme variables and layout
│       ├── app.js                # Drag/drop upload, live validation, CSV/JSON exports
│       ├── logo.svg              # Document-scanner icon & favicon
│       └── hero-bg.jpg           # Editorial invoice desk intro background
├── scripts/
│   └── benchmark.py              # Reproducible synthetic OCR accuracy benchmark
├── notebooks/
│   └── experiments.ipynb         # Interactive CV/OCR comparison notebook
├── src/
│   ├── main.py                   # CLI entry point
│   ├── preprocessing/
│   │   ├── image_loader.py       # Image loading, PDF text layer & rendering
│   │   ├── grayscale.py
│   │   ├── noise_removal.py
│   │   ├── thresholding.py
│   │   └── pipeline.py           # Deskew, shadow removal, NLM denoise, border suppression
│   ├── ocr/
│   │   ├── tesseract_engine.py   # Cross-platform Tesseract wrapper + confidence
│   │   ├── text_extractor.py
│   │   └── multi_pass.py         # Best-of-N preprocessing & PSM selector
│   ├── extraction/               # Invoice header, totals, line items, validation
│   └── utils/
│       ├── export.py             # CSV export helper
│       └── file_handler.py       # Validation, safe I/O, logging
├── tests/
│   ├── test_preprocessing.py
│   ├── test_ocr.py
│   ├── test_extraction.py
│   ├── test_export.py
│   └── test_web.py
├── docs/
│   ├── project_documentation.md
│   └── benchmark_results.md
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Reproducible Accuracy Benchmark

Run `python -m scripts.benchmark` to evaluate synthetic clean, shadowed, noisy, and tilted invoices. See [docs/benchmark_results.md](docs/benchmark_results.md) for the full report (`32/32` fields across 4 test cases, with `3.45°` auto-deskew recovery on a `3.5°` tilted scan).

---

## Current Limitations & Next Steps (Toward CostPilot)

- OCR is never 100% accurate on stamped, handwritten, or ultra-low-DPI (`<150 DPI`) scans; DocuScan AI flags uncertain results instead of guessing.
- Next step toward **CostPilot**: benchmark against a labeled set of real invoices and add a pluggable local vision-language model (e.g., `Qwen2.5-VL` or `LayoutLMv3`) behind the same JSON schema.
