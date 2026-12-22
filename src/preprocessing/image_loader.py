"""Image and PDF document loading utilities using OpenCV, Pillow, and pypdfium2."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.utils.file_handler import (
    SUPPORTED_IMAGE_EXTENSIONS,
    get_logger,
    validate_file_bytes,
    validate_file_path,
)

logger = get_logger(__name__)


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image file from disk as a BGR NumPy array.

    Args:
        image_path: Path to a PNG, JPG, or JPEG image.

    Returns:
        Loaded image array in OpenCV BGR format.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    # cv2.imread fails on some Unicode Windows paths; imdecode via read_bytes is safer.
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise ValueError(f"Image file is empty: {path}")

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {path}")

    logger.info("Loaded image %s with shape %s", path.name, image.shape)
    return image


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw PNG/JPG/JPEG bytes into an OpenCV BGR NumPy array."""
    if not image_bytes:
        raise ValueError("Image data is empty.")

    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not decode image bytes. The file may be corrupted.")

    return image


def render_pdf_bytes_to_images(
    pdf_bytes: bytes,
    scale: float = 3.0,
    max_pages: int = 10,
) -> list[np.ndarray]:
    """Render PDF pages into BGR NumPy arrays locally using pypdfium2.

    A scale of 3.0 converts standard 72 DPI PDFs to ~216 DPI, which provides
    crisp glyphs for Tesseract OCR without excessive RAM usage.

    Args:
        pdf_bytes: Raw bytes of a PDF file.
        scale: Rendering scale multiplier (e.g., 3.0 ≈ 216 DPI, 4.0 ≈ 288 DPI).
        max_pages: Maximum number of pages to render to bound memory use.

    Returns:
        List of rendered page images as BGR NumPy arrays.

    Raises:
        RuntimeError: If pypdfium2 is not installed.
        ValueError: If the PDF is invalid, encrypted, or contains no pages.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires 'pypdfium2'. Install it with: pip install pypdfium2"
        ) from exc

    if not pdf_bytes:
        raise ValueError("PDF data is empty.")

    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:
        raise ValueError(f"Could not open PDF document: {exc}") from exc

    try:
        total_pages = len(pdf)
        if total_pages == 0:
            raise ValueError("PDF document contains no pages.")

        pages_to_render = min(total_pages, max_pages)
        if total_pages > max_pages:
            logger.warning(
                "PDF has %d pages; rendering the first %d pages.",
                total_pages,
                max_pages,
            )

        images: list[np.ndarray] = []
        for page_index in range(pages_to_render):
            page = pdf[page_index]
            try:
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil().convert("RGB")
                rgb_array = np.array(pil_image)
                bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
                images.append(bgr_array)
            finally:
                page.close()

        logger.info("Rendered %d page(s) from PDF at scale %.1f", len(images), scale)
        return images
    finally:
        pdf.close()


def extract_pdf_text_pages(
    pdf_bytes: bytes,
    max_pages: int = 10,
) -> list[str]:
    """Extract embedded selectable text per page from a digital PDF via pypdfium2.

    Returns a list of strings (one per page). Scanned/image-only PDFs return empty
    or near-empty strings so the caller knows to fall back to OCR.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            "PDF support requires 'pypdfium2'. Install it with: pip install pypdfium2"
        ) from exc

    if not pdf_bytes:
        raise ValueError("PDF data is empty.")

    try:
        pdf = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:
        raise ValueError(f"Could not open PDF document: {exc}") from exc

    try:
        pages_to_read = min(len(pdf), max_pages)
        texts: list[str] = []
        for idx in range(pages_to_read):
            page = pdf[idx]
            textpage = None
            try:
                textpage = page.get_textpage()
                raw = textpage.get_text_range() or ""
                # Normalize Windows CRLF and collapse blank padding cleanly.
                texts.append(raw.replace("\r\n", "\n").replace("\r", "\n").strip())
            finally:
                if textpage is not None:
                    textpage.close()
                page.close()
        return texts
    finally:
        pdf.close()


def load_document_pages(
    file_path: str | Path,
    pdf_scale: float = 3.0,
    max_pages: int = 10,
) -> list[np.ndarray]:
    """Validate and load a PNG, JPG, JPEG, or PDF file into BGR page images."""
    path = validate_file_path(file_path)
    suffix = path.suffix.lower()

    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return [load_image(path)]
    if suffix == ".pdf":
        return render_pdf_bytes_to_images(
            path.read_bytes(), scale=pdf_scale, max_pages=max_pages
        )

    raise ValueError(f"Unsupported document extension: {suffix}")


def load_document_pages_from_bytes(
    data: bytes,
    filename: str,
    pdf_scale: float = 3.0,
    max_pages: int = 10,
) -> list[np.ndarray]:
    """Validate and load uploaded document bytes into BGR page images."""
    suffix = validate_file_bytes(data, filename)

    if suffix in SUPPORTED_IMAGE_EXTENSIONS:
        return [load_image_from_bytes(data)]
    if suffix == ".pdf":
        return render_pdf_bytes_to_images(data, scale=pdf_scale, max_pages=max_pages)

    raise ValueError(f"Unsupported document extension: {suffix}")
