"""File handling, validation, output persistence, and logging utilities."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})
SUPPORTED_EXTENSIONS: frozenset[str] = SUPPORTED_IMAGE_EXTENSIONS | {".pdf"}
DEFAULT_MAX_FILE_SIZE_MB: float = 15.0

# Magic byte signatures used to reject renamed or obviously corrupted files.
_MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".pdf": (b"%PDF-",),
}


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted logger for DocuScan AI modules."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


logger = get_logger(__name__)


def sanitize_filename(filename: str) -> str:
    """Convert an arbitrary filename stem into a safe filesystem name."""
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or "document"


def validate_file_extension(filename: str | Path) -> str:
    """Validate that the file extension is supported and return it lowercase."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{suffix or '(none)'}'. "
            f"Supported formats: {supported}."
        )
    return suffix


def validate_file_bytes(
    data: bytes,
    filename: str,
    max_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> str:
    """Validate uploaded document bytes for type, size, and header signature.

    Args:
        data: Raw file bytes.
        filename: Original filename (used for extension check).
        max_size_mb: Maximum allowed size in megabytes.

    Returns:
        Validated lowercase extension (e.g., ``'.png'`` or ``'.pdf'``).

    Raises:
        ValueError: If empty, oversized, unsupported extension, or invalid header.
    """
    suffix = validate_file_extension(filename)

    if not data:
        raise ValueError("Uploaded file is empty.")

    max_bytes = int(max_size_mb * 1024 * 1024)
    if len(data) > max_bytes:
        actual_mb = len(data) / (1024 * 1024)
        raise ValueError(
            f"File size ({actual_mb:.2f} MB) exceeds the {max_size_mb:.1f} MB limit."
        )

    signatures = _MAGIC_SIGNATURES.get(suffix, ())
    if signatures and not any(data.startswith(sig) for sig in signatures):
        raise ValueError(
            f"File '{Path(filename).name}' does not appear to be a valid "
            f"{suffix.lstrip('.').upper()} file."
        )

    return suffix


def validate_file_path(
    file_path: str | Path,
    max_size_mb: float = DEFAULT_MAX_FILE_SIZE_MB,
) -> Path:
    """Validate a local document path for existence, type, size, and header."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    suffix = validate_file_extension(path)
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"Document is empty: {path}")

    max_bytes = int(max_size_mb * 1024 * 1024)
    if size > max_bytes:
        actual_mb = size / (1024 * 1024)
        raise ValueError(
            f"File size ({actual_mb:.2f} MB) exceeds the {max_size_mb:.1f} MB limit."
        )

    header = path.read_bytes()[:16]
    signatures = _MAGIC_SIGNATURES.get(suffix, ())
    if signatures and not any(header.startswith(sig) for sig in signatures):
        raise ValueError(
            f"File '{path.name}' does not appear to be a valid "
            f"{suffix.lstrip('.').upper()} file."
        )

    return path


def ensure_parent_dir(file_path: str | Path) -> Path:
    """Create parent directories if needed and return the resolved Path object."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_text(text: str, output_path: str | Path) -> Path:
    """Save extracted text as UTF-8."""
    path = ensure_parent_dir(output_path)
    path.write_text(text, encoding="utf-8")
    logger.info("Saved extracted text to %s", path)
    return path


def save_json(data: dict[str, Any], output_path: str | Path) -> Path:
    """Save structured invoice data as formatted UTF-8 JSON."""
    path = ensure_parent_dir(output_path)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved JSON output to %s", path)
    return path
