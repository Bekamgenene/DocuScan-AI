"""Tests for image/PDF loading, validation, and OpenCV preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.preprocessing.grayscale import convert_to_grayscale
from src.preprocessing.image_loader import (
    load_document_pages,
    load_document_pages_from_bytes,
    load_image,
    load_image_from_bytes,
    render_pdf_bytes_to_images,
)
from src.preprocessing.noise_removal import remove_noise
from src.preprocessing.pipeline import (
    deskew_image,
    detect_skew_angle,
    enhance_contrast,
    estimate_image_quality,
    estimate_noise_sigma,
    normalize_illumination,
    preprocess_image,
    remove_table_lines,
    resize_for_ocr,
    suppress_colored_noise_and_stamps,
)
from src.preprocessing.thresholding import apply_threshold
from src.utils.file_handler import sanitize_filename, validate_file_bytes, validate_file_extension


def _make_sample_bgr(width: int = 400, height: int = 200) -> np.ndarray:
    """Create a synthetic white page with crisp dark rectangles/text."""
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(img, "INVOICE TEST 123", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    return img


def _encode_png_bytes(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _make_pdf_bytes(width: int = 600, height: int = 400) -> bytes:
    pil_img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PDF")
    return buffer.getvalue()


def test_load_image_valid_and_missing(tmp_path: Path) -> None:
    sample = _make_sample_bgr()
    img_path = tmp_path / "invoice.png"
    img_path.write_bytes(_encode_png_bytes(sample))

    loaded = load_image(img_path)
    assert loaded.shape == sample.shape
    assert loaded.dtype == np.uint8

    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "does_not_exist.png")


def test_load_image_invalid_file(tmp_path: Path) -> None:
    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not a real image")

    with pytest.raises(ValueError, match="Could not read image"):
        load_image(bad_file)


def test_load_image_from_bytes_invalid() -> None:
    with pytest.raises(ValueError, match="empty"):
        load_image_from_bytes(b"")
    with pytest.raises(ValueError, match="Could not decode"):
        load_image_from_bytes(b"garbage")


def test_grayscale_conversion() -> None:
    color = _make_sample_bgr()
    gray = convert_to_grayscale(color)
    assert gray.ndim == 2
    assert gray.shape == color.shape[:2]

    # Passing an already-grayscale image returns a copy cleanly.
    gray_again = convert_to_grayscale(gray)
    assert gray_again.ndim == 2
    assert np.array_equal(gray, gray_again)

    with pytest.raises(ValueError):
        convert_to_grayscale(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["median", "gaussian", "bilateral", "none"])
def test_noise_removal_methods(method: str) -> None:
    gray = convert_to_grayscale(_make_sample_bgr())
    denoised = remove_noise(gray, method=method, kernel_size=3)
    assert denoised.shape == gray.shape
    assert denoised.dtype == np.uint8


def test_noise_removal_invalid_inputs() -> None:
    gray = convert_to_grayscale(_make_sample_bgr())
    with pytest.raises(ValueError):
        remove_noise(gray, method="median", kernel_size=4)
    with pytest.raises(ValueError):
        remove_noise(gray, method="unknown")
    with pytest.raises(ValueError):
        remove_noise(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["adaptive", "otsu", "none"])
def test_thresholding_methods(method: str) -> None:
    gray = convert_to_grayscale(_make_sample_bgr())
    result = apply_threshold(gray, method=method)
    assert result.shape == gray.shape
    if method in ("adaptive", "otsu"):
        unique_values = set(np.unique(result))
        assert unique_values.issubset({0, 255})


def test_thresholding_invalid_inputs() -> None:
    gray = convert_to_grayscale(_make_sample_bgr())
    with pytest.raises(ValueError):
        apply_threshold(gray, method="adaptive", block_size=10)
    with pytest.raises(ValueError):
        apply_threshold(gray, method="invalid_method")


def test_resize_enhance_and_pipeline(tmp_path: Path) -> None:
    small = _make_sample_bgr(width=500, height=300)
    upscaled = resize_for_ocr(small, min_width=1000, max_width=2000)
    assert upscaled.shape[1] == 1000

    large = _make_sample_bgr(width=4000, height=2000)
    downscaled = resize_for_ocr(large, min_width=1000, max_width=2000)
    assert downscaled.shape[1] == 2000

    gray = convert_to_grayscale(small)
    enhanced = enhance_contrast(gray)
    assert enhanced.shape == gray.shape

    metrics = estimate_image_quality(small)
    assert metrics.width == 500
    assert metrics.is_low_resolution is True

    out_path = tmp_path / "processed.png"
    processed, meta = preprocess_image(small, mode="auto", output_path=out_path)
    assert processed.ndim == 2
    assert out_path.exists()
    assert meta["mode"] == "auto"
    assert isinstance(meta["steps_applied"], list)


def test_file_validation_and_pdf_rendering(tmp_path: Path) -> None:
    assert validate_file_extension("invoice.PDF") == ".pdf"
    with pytest.raises(ValueError, match="Unsupported file type"):
        validate_file_extension("script.exe")

    png_bytes = _encode_png_bytes(_make_sample_bgr())
    assert validate_file_bytes(png_bytes, "scan.png") == ".png"

    with pytest.raises(ValueError, match="empty"):
        validate_file_bytes(b"", "scan.png")

    with pytest.raises(ValueError, match="limit"):
        validate_file_bytes(png_bytes, "scan.png", max_size_mb=0.0001)

    with pytest.raises(ValueError, match="does not appear to be a valid"):
        validate_file_bytes(b"fake png bytes", "scan.png")

    pdf_bytes = _make_pdf_bytes()
    pages = render_pdf_bytes_to_images(pdf_bytes, scale=1.0)
    assert len(pages) == 1
    assert pages[0].ndim == 3

    loaded_pages = load_document_pages_from_bytes(pdf_bytes, "invoice.pdf", pdf_scale=1.0)
    assert len(loaded_pages) == 1

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(pdf_bytes)
    disk_pages = load_document_pages(pdf_path, pdf_scale=1.0)
    assert len(disk_pages) == 1

    with pytest.raises(ValueError, match="Could not open PDF"):
        render_pdf_bytes_to_images(b"%PDF-corrupted")

    assert sanitize_filename("../weird invoice (1).pdf") == "weird_invoice_1"


def test_noise_shadow_border_and_deskew_utilities() -> None:
    canvas = np.full((600, 900, 3), 245, dtype=np.uint8)
    for idx, line in enumerate(
        ("COMMERCIAL INVOICE", "Invoice No: INV-100", "Supplier: Demo Co", "Total: 500.00")
    ):
        cv2.putText(canvas, line, (60, 120 + idx * 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)

    gray = convert_to_grayscale(canvas)
    clean_sigma = estimate_noise_sigma(gray)

    rng = np.random.default_rng(7)
    noisy_gray = np.clip(gray.astype(np.float32) + rng.normal(0, 18, gray.shape), 0, 255).astype(np.uint8)
    noisy_sigma = estimate_noise_sigma(noisy_gray)
    assert noisy_sigma > clean_sigma

    # Shadow removal reduces uneven lighting variance across the page.
    xx = np.linspace(0.45, 1.0, gray.shape[1], dtype=np.float32)[None, :]
    shadowed = np.clip(gray * xx, 0, 255).astype(np.uint8)
    fixed = normalize_illumination(shadowed)
    assert float(np.std(fixed[0:40, :])) < float(np.std(shadowed[0:40, :]))

    # Skew detection + correction works even with text tilted ~4 degrees.
    M = cv2.getRotationMatrix2D((450, 300), -4.0, 1.0)
    tilted = cv2.warpAffine(canvas, M, (900, 600), borderValue=(255, 255, 255))
    detected = detect_skew_angle(convert_to_grayscale(tilted))
    assert abs(detected) > 1.0
    straight, applied = deskew_image(tilted)
    assert straight.shape == tilted.shape
    assert abs(applied) > 1.0

    # Color suppression & table-line removal preserve shape and uint8 type.
    assert suppress_colored_noise_and_stamps(canvas).shape == gray.shape
    assert remove_table_lines(gray).shape == gray.shape

    for mode in ("noisy_scan", "shadow_removal", "border_suppressed"):
        proc, meta = preprocess_image(tilted, mode=mode, min_width=900)
        assert proc.ndim == 2
        assert meta["mode"] == mode

