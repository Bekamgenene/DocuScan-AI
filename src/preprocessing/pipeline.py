"""Noise-resilient document preprocessing pipeline for high-accuracy OCR.

Includes:
- Smart DPI-oriented resizing (upscale low-DPI screenshots, cap huge photos).
- High-frequency noise estimation (Laplacian MAD estimator).
- Illumination normalization / shadow removal (morphological background division).
- Colored stamp & box-border suppression (helps boxed commercial invoices).
- Automatic skew angle detection & deskewing.
- Non-local means denoising for genuinely grainy/noisy scans.
- Adaptive & Otsu binarization when uneven lighting or heavy noise warrants it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing.grayscale import convert_to_grayscale
from src.preprocessing.noise_removal import remove_noise
from src.preprocessing.thresholding import apply_threshold
from src.utils.file_handler import ensure_parent_dir, get_logger

logger = get_logger(__name__)

PREPROCESSING_MODES: tuple[str, ...] = (
    "auto",
    "noisy_scan",
    "shadow_removal",
    "border_suppressed",
    "enhanced_grayscale",
    "binary_otsu",
    "binary_adaptive",
    "raw_grayscale",
)


@dataclass
class ImageQualityMetrics:
    """Heuristics describing image readiness for Tesseract OCR."""

    width: int
    height: int
    mean_brightness: float
    contrast_std: float
    blur_score: float
    noise_sigma: float
    background_std: float
    skew_angle: float
    is_low_resolution: bool
    has_uneven_lighting: bool
    is_low_contrast: bool
    is_blurry: bool
    is_noisy: bool
    is_skewed: bool


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Estimate additive Gaussian/grain noise using the Laplacian MAD method.

    Downsamples large images first so text edges don't dominate the estimate and
    computation stays fast. Higher values (~>6-8) indicate visibly grainy/noisy scans.
    """
    h, w = gray.shape[:2]
    sample = gray
    if max(h, w) > 1200:
        scale = 1200.0 / max(h, w)
        sample = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    # Standard Immerkaer fast noise-variance estimation kernel.
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = cv2.filter2D(sample.astype(np.float64), -1, kernel)

    # Suppress strong text/border edges by evaluating the lower 80% magnitude pixels.
    abs_resp = np.abs(response)
    cutoff = np.percentile(abs_resp, 80)
    flat_resp = abs_resp[abs_resp <= cutoff]
    if flat_resp.size == 0:
        return 0.0

    sigma = float(np.mean(flat_resp) * np.sqrt(np.pi / 2.0) / 6.0)
    return round(sigma, 2)


def detect_skew_angle(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate dominant text tilt angle (degrees) via minAreaRect on text pixels.

    Normalizes uneven illumination first so shadows never merge text lines into
    one giant blob during Otsu thresholding. Returns 0.0 when no reliable skew
    is detected or the image is nearly blank.
    """
    h, w = gray.shape[:2]
    work = gray
    if max(h, w) > 1200:
        scale = 1200.0 / max(h, w)
        work = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    # Remove shadows before thresholding so dark corners don't hide text lines.
    work = normalize_illumination(work)

    # Invert Otsu so dark text strokes become white foreground pixels.
    _, binary = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Close characters horizontally into word/line blobs so orientation reflects text lines.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    weights: list[float] = []

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        # Keep wide text-line-like regions; ignore tiny specks and vertical borders.
        if cw < 60 or ch < 8 or ch > cw * 0.6:
            continue
        rect = cv2.minAreaRect(cnt)
        angle = rect[-1]
        rw, rh = rect[1]
        if rw < rh:
            angle = angle + 90.0
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0
        if abs(angle) <= max_angle:
            angles.append(float(angle))
            weights.append(float(cw))

    if len(angles) < 3:
        return 0.0

    # Weighted median is robust against stray stamps, logos, or angled lines.
    order = np.argsort(angles)
    sorted_angles = np.array(angles)[order]
    sorted_weights = np.array(weights)[order]
    cumsum = np.cumsum(sorted_weights)
    cutoff = cumsum[-1] / 2.0
    median_angle = float(sorted_angles[np.searchsorted(cumsum, cutoff)])
    return round(median_angle, 2)


def deskew_image(image: np.ndarray, angle: float | None = None, min_angle: float = 0.6) -> tuple[np.ndarray, float]:
    """Rotate an image to correct document tilt while filling corners with white."""
    gray = convert_to_grayscale(image)
    detected = detect_skew_angle(gray) if angle is None else float(angle)

    if abs(detected) < min_angle:
        return image.copy(), 0.0

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, detected, 1.0)
    border_val: int | tuple[int, int, int] = 255 if image.ndim == 2 else (255, 255, 255)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    logger.info("Deskewed image by %.2f degrees", detected)
    return rotated, detected


def estimate_image_quality(image: np.ndarray) -> ImageQualityMetrics:
    """Measure resolution, brightness, contrast, blur, noise, lighting, and skew."""
    gray = convert_to_grayscale(image)
    height, width = gray.shape[:2]

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    noise_sigma = estimate_noise_sigma(gray)
    skew_angle = detect_skew_angle(gray)

    cell_h = max(1, height // 4)
    cell_w = max(1, width // 4)
    bg_samples = []
    for row in range(0, height, cell_h):
        for col in range(0, width, cell_w):
            patch = gray[row : row + cell_h, col : col + cell_w]
            if patch.size:
                bg_samples.append(float(np.percentile(patch, 90)))
    background_std = float(np.std(bg_samples)) if bg_samples else 0.0

    return ImageQualityMetrics(
        width=width,
        height=height,
        mean_brightness=round(mean_brightness, 2),
        contrast_std=round(contrast_std, 2),
        blur_score=round(blur_score, 2),
        noise_sigma=noise_sigma,
        background_std=round(background_std, 2),
        skew_angle=skew_angle,
        is_low_resolution=width < 1600,
        has_uneven_lighting=background_std > 22.0,
        is_low_contrast=contrast_std < 38.0,
        is_blurry=blur_score < 120.0,
        is_noisy=noise_sigma > 5.0,
        is_skewed=abs(skew_angle) >= 0.6,
    )


def resize_for_ocr(
    image: np.ndarray,
    min_width: int = 1800,
    max_width: int = 3200,
) -> np.ndarray:
    """Scale images so text glyphs sit near Tesseract's optimal ~300 DPI range."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    height, width = image.shape[:2]
    if width < min_width:
        scale = min_width / float(width)
        new_size = (int(round(width * scale)), int(round(height * scale)))
        logger.info("Upscaling image from %dx%d to %dx%d", width, height, *new_size)
        return cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)

    if width > max_width:
        scale = max_width / float(width)
        new_size = (int(round(width * scale)), int(round(height * scale)))
        logger.info("Downscaling image from %dx%d to %dx%d", width, height, *new_size)
        return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)

    return image.copy()


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Apply CLAHE (local contrast enhancement) to a grayscale image."""
    gray = convert_to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(gray)


def normalize_illumination(image: np.ndarray) -> np.ndarray:
    """Remove shadows and uneven paper lighting by dividing by estimated background."""
    gray = convert_to_grayscale(image)
    # Estimate smooth paper illumination using dilation + large Gaussian blur.
    kernel_size = max(15, (min(gray.shape[:2]) // 40) | 1)
    dilated = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    background = cv2.GaussianBlur(dilated, (kernel_size, kernel_size), 0)
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def suppress_colored_noise_and_stamps(image: np.ndarray) -> np.ndarray:
    """Suppress only vividly saturated colored borders, badges, and stamps.

    Uses a conservative threshold (high saturation AND medium-high brightness)
    so anti-aliased dark text edges are never eroded.
    """
    if image.ndim != 3 or image.shape[2] < 3:
        return convert_to_grayscale(image)

    bgr = image[:, :, :3]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Only lift vividly colored pixels (e.g. bright red stamps, blue/green frames).
    colored_mask = (sat > 150) & (val > 120)
    cleaned = bgr.copy()
    cleaned[colored_mask] = (255, 255, 255)
    return convert_to_grayscale(cleaned)


def remove_table_lines(gray: np.ndarray) -> np.ndarray:
    """Remove long horizontal and vertical table borders while preserving text strokes."""
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = gray.shape[:2]

    horiz_len = max(35, w // 22)
    vert_len = max(35, h // 22)

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))

    horiz_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
    vert_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, vert_kernel, iterations=1)

    lines_mask = cv2.bitwise_or(horiz_lines, vert_lines)
    # Slightly dilate the mask so anti-aliased edge halos around lines vanish cleanly.
    lines_mask = cv2.dilate(lines_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)

    result = gray.copy()
    result[lines_mask > 0] = 255
    return result


def denoise_for_noisy_scan(gray: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Apply Non-Local Means denoising — far better than median blur for text clarity."""
    return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7, searchWindowSize=21)


def sharpen_mild(gray: np.ndarray) -> np.ndarray:
    """Apply a gentle unsharp mask to crisp up slightly blurry scans."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.4)
    return cv2.addWeighted(gray, 1.45, blurred, -0.45, 0)


def preprocess_image(
    image: np.ndarray,
    mode: str = "auto",
    output_path: str | Path | None = None,
    min_width: int = 1800,
    max_width: int = 3200,
) -> tuple[np.ndarray, dict[str, object]]:
    """Run the document preprocessing pipeline and report applied steps.

    Returns:
        Tuple of ``(processed_image, metadata_dict)``.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    mode_key = mode.lower().strip()
    if mode_key not in PREPROCESSING_MODES:
        raise ValueError(
            f"Unsupported preprocessing mode '{mode}'. "
            f"Choose from: {', '.join(PREPROCESSING_MODES)}."
        )

    metrics = estimate_image_quality(image)
    steps: list[str] = []

    working = resize_for_ocr(image, min_width=min_width, max_width=max_width)
    if working.shape[:2] != image.shape[:2]:
        steps.append(f"resize ({image.shape[1]}x{image.shape[0]} -> {working.shape[1]}x{working.shape[0]})")

    if metrics.is_skewed and mode_key in {"auto", "noisy_scan", "shadow_removal", "border_suppressed"}:
        working, applied_angle = deskew_image(working, angle=metrics.skew_angle)
        if applied_angle != 0.0:
            steps.append(f"deskew ({applied_angle:+.2f} deg)")

    if mode_key == "raw_grayscale":
        processed = convert_to_grayscale(working)
        steps.append("grayscale")
    elif mode_key == "enhanced_grayscale":
        gray = convert_to_grayscale(working)
        steps.append("grayscale")
        processed = remove_noise(gray, method="bilateral")
        steps.append("bilateral_denoise")
        processed = enhance_contrast(processed, clip_limit=1.8)
        steps.append("clahe_contrast")
    elif mode_key == "shadow_removal":
        gray = normalize_illumination(working)
        steps.extend(["grayscale", "illumination_normalization"])
        if metrics.is_noisy:
            gray = denoise_for_noisy_scan(gray, strength=min(14.0, max(7.0, metrics.noise_sigma * 1.1)))
            steps.append("nlm_denoise")
        processed = gray
    elif mode_key == "border_suppressed":
        gray = suppress_colored_noise_and_stamps(working)
        steps.append("vivid_stamp_suppression")
        gray = normalize_illumination(gray)
        steps.append("illumination_normalization")
        processed = remove_table_lines(gray)
        steps.append("table_line_removal")
    elif mode_key == "noisy_scan":
        gray = normalize_illumination(working)
        steps.extend(["grayscale", "illumination_normalization"])
        strength = min(16.0, max(8.0, metrics.noise_sigma * 1.25))
        processed = denoise_for_noisy_scan(gray, strength=strength)
        steps.append(f"nlm_denoise (h={strength:.1f})")
    elif mode_key == "binary_otsu":
        gray = convert_to_grayscale(working)
        steps.append("grayscale")
        denoised = remove_noise(gray, method="gaussian", kernel_size=3)
        steps.append("gaussian_denoise")
        processed = apply_threshold(denoised, method="otsu")
        steps.append("otsu_threshold")
    elif mode_key == "binary_adaptive":
        gray = convert_to_grayscale(working)
        steps.append("grayscale")
        denoised = remove_noise(gray, method="median", kernel_size=3)
        steps.append("median_denoise")
        processed = apply_threshold(denoised, method="adaptive", block_size=31, c=11)
        steps.append("adaptive_threshold")
    else:  # auto
        processed = convert_to_grayscale(working)
        steps.append("grayscale")

        if metrics.has_uneven_lighting:
            processed = normalize_illumination(processed)
            steps.append("illumination_normalization")

        if metrics.is_noisy:
            strength = min(16.0, max(8.0, metrics.noise_sigma * 1.2))
            processed = denoise_for_noisy_scan(processed, strength=strength)
            steps.append(f"nlm_denoise (h={strength:.1f})")

        if metrics.is_low_contrast:
            processed = enhance_contrast(processed, clip_limit=2.0)
            steps.append("clahe_contrast")

        if metrics.is_blurry and not metrics.is_noisy:
            processed = sharpen_mild(processed)
            steps.append("mild_sharpen")
        else:
            steps.append("preserved_grayscale_for_tesseract")

    if output_path is not None:
        out_path = ensure_parent_dir(output_path)
        success, encoded = cv2.imencode(out_path.suffix or ".png", processed)
        if not success:
            raise ValueError(f"Could not encode processed image for saving: {out_path}")
        out_path.write_bytes(encoded.tobytes())
        logger.info("Saved processed image to %s", out_path)

    metadata: dict[str, object] = {
        "mode": mode_key,
        "steps_applied": steps,
        "original_shape": list(image.shape),
        "processed_shape": list(processed.shape),
        "quality_metrics": {
            "mean_brightness": metrics.mean_brightness,
            "contrast_std": metrics.contrast_std,
            "blur_score": metrics.blur_score,
            "noise_sigma": metrics.noise_sigma,
            "background_std": metrics.background_std,
            "skew_angle": metrics.skew_angle,
            "is_low_resolution": metrics.is_low_resolution,
            "has_uneven_lighting": metrics.has_uneven_lighting,
            "is_low_contrast": metrics.is_low_contrast,
            "is_blurry": metrics.is_blurry,
            "is_noisy": metrics.is_noisy,
            "is_skewed": metrics.is_skewed,
        },
    }
    return processed, metadata
