"""Unit tests for PyMuPDF-based PDF text extraction."""

import pytest

from app.services.pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    PasswordProtectedPDFError,
    extract_text_from_pdf,
)


def test_extract_single_page_pdf(sample_resume_pdf: bytes):
    result = extract_text_from_pdf(sample_resume_pdf)
    assert result.total_pages == 1
    assert result.has_extractable_text is True
    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1
    assert "Jane Doe" in result.pages[0].page_text
    assert "FastAPI" in result.full_text


def test_extract_multipage_pdf_with_empty_page(multipage_resume_pdf: bytes):
    result = extract_text_from_pdf(multipage_resume_pdf)
    assert result.total_pages == 3
    assert result.has_extractable_text is True
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert "John Smith" in result.pages[0].page_text
    assert result.pages[1].page_text.strip() == ""
    assert "EDUCATION" in result.pages[2].page_text


def test_extract_blank_pdf_marks_no_extractable_text(blank_scanned_pdf: bytes):
    result = extract_text_from_pdf(blank_scanned_pdf)
    assert result.total_pages == 1
    assert result.has_extractable_text is False
    assert result.full_text == ""


def test_extract_password_protected_pdf_raises(password_protected_pdf: bytes):
    with pytest.raises(PasswordProtectedPDFError):
        extract_text_from_pdf(password_protected_pdf)


def test_extract_corrupted_pdf_raises(corrupted_pdf: bytes):
    with pytest.raises(CorruptedPDFError):
        extract_text_from_pdf(corrupted_pdf)


def test_extract_empty_bytes_raises():
    with pytest.raises(EmptyPDFError):
        extract_text_from_pdf(b"")
