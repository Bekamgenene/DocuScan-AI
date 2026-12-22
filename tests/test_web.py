"""Integration tests for the Starlette web API and multi-pass OCR engine."""

from __future__ import annotations

import asyncio
import json

import cv2
import numpy as np
import pytest

from src.ocr.multi_pass import run_best_ocr
from src.ocr.tesseract_engine import TESSERACT_CMD
from web.server import _process_document_bytes, app


def _make_noisy_shadowed_invoice_bytes() -> tuple[bytes, np.ndarray]:
    canvas = np.full((720, 1150, 3), 245, dtype=np.uint8)
    lines = [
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
    y = 65
    for line in lines:
        cv2.putText(canvas, line, (50, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 2, cv2.LINE_AA)
        y += 58

    xx = np.linspace(0.55, 1.0, canvas.shape[1], dtype=np.float32)[None, :, None]
    rng = np.random.default_rng(123)
    degraded = np.clip(canvas * xx + rng.normal(0, 12, canvas.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", degraded)
    assert ok
    return buf.tobytes(), degraded


def _asgi_request(
    method: str,
    path: str,
    body: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> tuple[int, bytes]:
    """Minimal dependency-free ASGI runner for Starlette endpoint tests."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "headers": headers or [],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    sent = False
    disconnect = asyncio.Event()
    status_code = 500
    response_chunks: list[bytes] = []

    async def receive() -> dict[str, object]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])  # type: ignore[arg-type]
        elif message["type"] == "http.response.body":
            response_chunks.append(bytes(message.get("body") or b""))  # type: ignore[arg-type]
            if not message.get("more_body", False):
                disconnect.set()

    async def run() -> None:
        await app(scope, receive, send)

    asyncio.run(run())
    return status_code, b"".join(response_chunks)


def test_web_health_and_index() -> None:
    code, body = _asgi_request("GET", "/")
    assert code == 200
    assert b"DocuScan AI" in body

    code, body = _asgi_request("GET", "/api/health")
    assert code == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["status"] == "ok"
    assert "noisy_scan" in payload["preprocessing_modes"]
    assert "shadow_removal" in payload["preprocessing_modes"]


def test_web_validate_endpoint() -> None:
    payload = json.dumps(
        {
            "invoice_data": {
                "invoice_number": "INV-1",
                "supplier": "Demo Co",
                "invoice_date": "2026-01-01",
                "currency": "USD",
                "subtotal": 100.0,
                "tax": 10.0,
                "shipping_cost": 0.0,
                "grand_total": 110.0,
                "line_items": [
                    {"description": "Cable", "quantity": 2, "unit_price": 50.0, "total_price": 100.0}
                ],
            },
            "ocr_confidence": 95.0,
        }
    ).encode("utf-8")
    code, body = _asgi_request(
        "POST",
        "/api/validate",
        body=payload,
        headers=[(b"content-type", b"application/json")],
    )
    assert code == 200
    report = json.loads(body.decode("utf-8"))
    assert report["needs_review"] is False
    assert report["missing_fields"] == []


def test_web_rejects_invalid_upload() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        _process_document_bytes(b"MZ\x90\x00", "malware.exe")


def test_web_export_csv_endpoint() -> None:
    payload = json.dumps(
        {
            "filename": "sample_invoice.png",
            "invoice_data": {
                "invoice_number": "INV-2026-99",
                "supplier": "Demo Supplier",
                "buyer": "Demo Buyer",
                "currency": "USD",
                "grand_total": 120.0,
                "needs_review": False,
                "line_items": [
                    {"description": "USB Cable", "quantity": 6, "unit_price": 20.0, "total_price": 120.0}
                ],
            },
        }
    ).encode("utf-8")
    code, body = _asgi_request(
        "POST",
        "/api/export/csv",
        body=payload,
        headers=[(b"content-type", b"application/json")],
    )
    assert code == 200
    csv_text = body.decode("utf-8")
    assert "invoice_number,invoice_date,supplier" in csv_text
    assert "INV-2026-99" in csv_text
    assert "USB Cable" in csv_text


@pytest.mark.skipif(not TESSERACT_CMD.exists(), reason="Local Tesseract OCR is not installed.")
def test_noisy_shadowed_invoice_multipass_accuracy() -> None:
    img_bytes, degraded = _make_noisy_shadowed_invoice_bytes()
    best = run_best_ocr(degraded, strategy="high_accuracy")
    inv = best["invoice_data"]
    assert inv["invoice_number"] == "INV-2026-777"
    assert inv["supplier"] == "Horizon Tech Supply"
    assert inv["buyer"] == "Atlas Builders Ltd"
    assert inv["invoice_date"] == "2026-08-21"
    assert inv["currency"] == "USD"
    assert inv["subtotal"] == 600.0
    assert inv["tax"] == 60.0
    assert inv["grand_total"] == 660.0
    assert len(inv["line_items"]) == 2
    assert inv["needs_review"] is False

    # Verify the web processing helper works end-to-end with fast mode.
    result = _process_document_bytes(
        img_bytes,
        "noisy_invoice.png",
        strategy="fast",
        preferred_mode="shadow_removal",
        preferred_psm=6,
    )
    assert result["invoice_data"]["grand_total"] == 660.0
    assert result["page_previews"][0]["original"].startswith("data:image/png;base64,")
    assert result["page_previews"][0]["processed"].startswith("data:image/png;base64,")
