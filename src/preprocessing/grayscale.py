"""Grayscale conversion step for document preprocessing."""

from __future__ import annotations

import cv2
import numpy as np


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a color image (BGR or BGRA) into a single-channel grayscale image.

    If the input is already 2D grayscale, a copy is returned unchanged.

    Args:
        image: Input OpenCV image as a NumPy array.

    Returns:
        2D uint8 grayscale image.
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 2:
        return image.copy()

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].copy()

    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")
