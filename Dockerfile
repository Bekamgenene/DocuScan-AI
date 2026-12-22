FROM python:3.11-slim

# Keep Tesseract single-threaded per process to avoid memory/CPU thrashing on
# constrained free-tier cloud containers (e.g. Render 512 MB / 0.1 CPU).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_THREAD_LIMIT=1 \
    HOST=0.0.0.0 \
    PORT=8000

# Install Tesseract OCR (English) and minimal OpenCV runtime libraries.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir opencv-python-headless pytesseract Pillow numpy pandas pypdfium2 starlette uvicorn python-multipart

COPY src ./src
COPY web ./web
COPY data/samples ./data/samples

EXPOSE 8000

CMD ["python", "-m", "web.server"]
