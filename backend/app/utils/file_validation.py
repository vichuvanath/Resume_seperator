"""Utilities for validating uploaded resume files and computing file hashes."""

import hashlib
from pathlib import Path
from typing import Optional

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}


class FileValidationError(Exception):
    """Raised when an uploaded file fails validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def compute_sha256(content: bytes) -> str:
    """Compute the hexadecimal SHA-256 digest of file bytes."""
    return hashlib.sha256(content).hexdigest()


def validate_pdf_upload(
    filename: Optional[str],
    content_type: Optional[str],
    content: bytes,
    max_file_size_bytes: int,
) -> str:
    """Validate an uploaded PDF file and return its sanitized filename.

    Checks filename extension, content type, non-empty payload, maximum size,
    and PDF magic header bytes.
    """
    if not filename or not filename.strip():
        raise FileValidationError("Uploaded file must have a valid filename.", status_code=400)

    clean_filename = Path(filename).name
    if Path(clean_filename).suffix.lower() != ".pdf":
        raise FileValidationError(
            f"Unsupported file format for '{clean_filename}'. Only .pdf files are allowed.",
            status_code=415,
        )

    if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise FileValidationError(
            f"Unsupported content type '{content_type}'. Expected application/pdf.",
            status_code=415,
        )

    if not content:
        raise FileValidationError(
            f"Uploaded file '{clean_filename}' is empty.",
            status_code=400,
        )

    if len(content) > max_file_size_bytes:
        max_mb = max_file_size_bytes / (1024 * 1024)
        raise FileValidationError(
            f"File '{clean_filename}' exceeds the maximum allowed size of {max_mb:.1f} MB.",
            status_code=413,
        )

    # PDF specification allows the %PDF- header within the first 1024 bytes.
    if b"%PDF-" not in content[:1024]:
        raise FileValidationError(
            f"Invalid PDF file '{clean_filename}': missing PDF header signature.",
            status_code=400,
        )

    return clean_filename
