"""Reproducible OCR & extraction accuracy benchmark for DocuScan AI.

Runs synthetic invoice test cases (clean, noisy, shadowed, and tilted) through
the actual preprocessing + multi-pass OCR + extraction pipeline and prints a
Markdown summary table of field-level accuracy, confidence, and latency.

Usage:
    python scripts/benchmark.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.ocr.multi_pass import run_best_ocr

EVAL_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "supplier",
    "buyer",
    "invoice_date",
    "currency",
    "subtotal",
    "tax",
    "grand_total",
)


@dataclass
class BenchmarkCase:
    name: str
    image: np.ndarray
    expected: dict[str, Any]
    expected_items: int


def _render_invoice(
    lines: list[str],
    shadow: bool = False,
    noise_sigma: float = 0.0,
    tilt_degrees: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    canvas = np.full((760, 1180, 3), 248, dtype=np.uint8)
    y = 65
    for line in lines:
        cv2.putText(
            canvas,
            line,
            (55, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
        y += 60

    img = canvas.astype(np.float32)
    if shadow:
        gradient = np.linspace(0.55, 1.0, img.shape[1], dtype=np.float32)[None, :, None]
        img = img * gradient
    if noise_sigma > 0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0, noise_sigma, img.shape)

    result = np.clip(img, 0, 255).astype(np.uint8)
    if abs(tilt_degrees) > 0.01:
        h, w = result.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -tilt_degrees, 1.0)
        result = cv2.warpAffine(result, matrix, (w, h), borderValue=(220, 220, 220))
    return result


def build_cases() -> list[BenchmarkCase]:
    base_lines = [
        "COMMERCIAL INVOICE",
        "Invoice No: INV-2026-777",
        "Supplier: Horizon Tech Supply",
        "Buyer: Atlas Builders Ltd",
        "Invoice Date: 2026-08-21",
        "Currency: USD",
        "Sensor Kit    10   45.00   450.00",
        "Power Unit     5   30.00   150.00",
        "Subtotal: 600.00",
        "Tax: 60.00",
        "Grand Total: USD 660.00",
    ]
    expected = {
        "invoice_number": "INV-2026-777",
        "supplier": "Horizon Tech Supply",
        "buyer": "Atlas Builders Ltd",
        "invoice_date": "2026-08-21",
        "currency": "USD",
        "subtotal": 600.0,
        "tax": 60.0,
        "grand_total": 660.0,
    }
    return [
        BenchmarkCase("Clean digital", _render_invoice(base_lines), expected, 2),
        BenchmarkCase(
            "Uneven shadow",
            _render_invoice(base_lines, shadow=True),
            expected,
            2,
        ),
        BenchmarkCase(
            "Shadow + noise (sigma=12)",
            _render_invoice(base_lines, shadow=True, noise_sigma=12.0, seed=7),
            expected,
            2,
        ),
        BenchmarkCase(
            "Shadow + noise + 3.5 deg tilt",
            _render_invoice(base_lines, shadow=True, noise_sigma=14.0, tilt_degrees=3.5, seed=42),
            expected,
            2,
        ),
    ]


def main() -> None:
    print("| Case | Winner | Confidence | Field Accuracy | Line Items | Latency (s) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")

    total_correct = 0
    total_fields = 0

    for case in build_cases():
        start = time.perf_counter()
        result = run_best_ocr(case.image, strategy="high_accuracy")
        elapsed = time.perf_counter() - start

        inv = result["invoice_data"]
        correct = sum(1 for field in EVAL_FIELDS if inv.get(field) == case.expected[field])
        total_correct += correct
        total_fields += len(EVAL_FIELDS)

        win = result["winning_config"]
        conf = result["ocr_details"]["avg_confidence"]
        conf_str = f"{conf:.1f}%" if conf is not None else "N/A"
        items_found = len(inv.get("line_items") or [])

        print(
            f"| {case.name} | `{win['mode']}` (PSM {win['psm']}) | {conf_str} | "
            f"{correct}/{len(EVAL_FIELDS)} | {items_found}/{case.expected_items} | {elapsed:.1f} |"
        )

    pct = (100.0 * total_correct / total_fields) if total_fields else 0.0
    print(f"\nOverall field accuracy: **{total_correct}/{total_fields} ({pct:.1f}%)**")


if __name__ == "__main__":
    main()
