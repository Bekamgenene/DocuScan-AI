"""Thresholding (binarization) utilities for OCR preprocessing."""

from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing.grayscale import convert_to_grayscale


def apply_threshold(
    image: np.ndarray,
    method: str = "adaptive",
    block_size: int = 31,
    c: int = 11,
) -> np.ndarray:
    """Convert a grayscale image into a binary (black-and-white) image.

    Args:
        image: Grayscale (or color, auto-converted) image array.
        method: One of ``'adaptive'``, ``'otsu'``, or ``'none'``.
        block_size: Odd neighborhood size (>= 3) used for adaptive thresholding.
        c: Constant subtracted from the weighted mean in adaptive thresholding.

    Returns:
        Binary uint8 image (or grayscale copy when ``method='none'``).
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    gray = convert_to_grayscale(image)
    method_key = method.lower().strip()

    if method_key == "none":
        return gray

    if method_key == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    if method_key == "adaptive":
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer >= 3.")
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c,
        )

    raise ValueError(
        f"Unsupported thresholding method '{method}'. "
        "Choose from: 'adaptive', 'otsu', 'none'."
    )
