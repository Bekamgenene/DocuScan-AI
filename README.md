# DocuScan AI

**Live Demo:** https://docuscan-ai-fx4u.onrender.com

DocuScan AI is a web application that extracts information from scanned and digital invoices (PNG, JPG, JPEG, and PDF) and converts it into structured JSON and CSV files.

I built this project to gain practical experience in Computer Vision, OCR, and document automation as a foundation for my final-year project, CostPilot.

## Features

- Supports images and PDF invoices.
- Image enhancement using OpenCV.
- Text extraction using Tesseract OCR.
- Multi-pass OCR for better extraction results.
- Extracts invoice details, totals, and line items.
- Detects missing information and calculation errors.
- Allows users to review and edit extracted data.
- Exports results as JSON, CSV, and text.
- No paid AI APIs required.

## Tech Stack

Python, OpenCV, Tesseract OCR, pypdfium2, Starlette, Uvicorn, HTML, CSS, JavaScript, and Pytest.

## Run Locally

Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki), then run:

```powershell
git clone https://github.com/Bekamgenene/DocuScan-AI.git
cd DocuScan-AI

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
python -m web.server
