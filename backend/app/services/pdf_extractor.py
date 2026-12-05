"""PDF text extraction service built on PyMuPDF."""

from dataclasses import dataclass

import pymupdf


class PDFExtractionError(Exception):
    """Base exception for PDF extraction failures."""


class CorruptedPDFError(PDFExtractionError):
    """Raised when a PDF cannot be parsed or is structurally corrupted."""


class PasswordProtectedPDFError(PDFExtractionError):
    """Raised when a PDF requires a password to open."""


class EmptyPDFError(PDFExtractionError):
    """Raised when a PDF contains zero pages."""


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text for a single PDF page."""

    page_number: int
    page_text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Structured result of extracting text from a PDF document."""

    total_pages: int
    pages: list[ExtractedPage]
    full_text: str
    has_extractable_text: bool


def extract_text_from_pdf(pdf_bytes: bytes) -> PDFExtractionResult:
    """Extract text page by page from raw PDF bytes using PyMuPDF.

    Preserves reading order and line breaks. Empty pages are retained in the
    page list; if no page contains extractable text, ``has_extractable_text``
    is False so the caller can mark the document as requiring OCR.
    """
    if not pdf_bytes:
        raise EmptyPDFError("Cannot extract text from an empty PDF payload.")

    try:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedPDFError(f"Failed to open PDF document: {exc}") from exc

    try:
        if doc.needs_pass:
            raise PasswordProtectedPDFError(
                "PDF is password-protected and cannot be processed without decryption."
            )

        total_pages = doc.page_count
        if total_pages == 0:
            raise EmptyPDFError("PDF document contains 0 pages.")

        pages: list[ExtractedPage] = []
        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            page_text = page.get_text("text", sort=True) or ""
            pages.append(
                ExtractedPage(
                    page_number=page_index + 1,
                    page_text=page_text,
                )
            )

        has_extractable_text = any(page.page_text.strip() for page in pages)
        full_text = "\n\n".join(page.page_text.rstrip() for page in pages).strip()

        return PDFExtractionResult(
            total_pages=total_pages,
            pages=pages,
            full_text=full_text,
            has_extractable_text=has_extractable_text,
        )
    except PDFExtractionError:
        raise
    except Exception as exc:
        raise CorruptedPDFError(f"Unexpected error while reading PDF pages: {exc}") from exc
    finally:
        doc.close()
