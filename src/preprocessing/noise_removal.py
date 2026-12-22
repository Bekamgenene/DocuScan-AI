"""Noise removal utilities for scanned document images."""

from __future__ import annotations

import cv2
import numpy as np


def remove_noise(
    image: np.ndarray,
    method: str = "median",
    kernel_size: int = 3,
) -> np.ndarray:
    """Remove small unwanted noise while preserving text edges when possible.

    Args:
        image: Input image as a NumPy array.
        method: One of ``'median'``, ``'gaussian'``, ``'bilateral'``, or ``'none'``.
        kernel_size: Odd kernel size >= 3 for median/gaussian blur.

    Returns:
        Denoised image array.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    method_key = method.lower().strip()
    if method_key == "none":
        return image.copy()

    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer >= 3.")

    if method_key == "median":
        return cv2.medianBlur(image, kernel_size)

    if method_key == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    if method_key == "bilateral":
        # Bilateral filtering smooths flat paper noise while keeping character edges sharp.
        return cv2.bilateralFilter(image, d=5, sigmaColor=50, sigmaSpace=50)

    raise ValueError(
        f"Unsupported denoising method '{method}'. "
        "Choose from: 'median', 'gaussian', 'bilateral', 'none'."
    )
