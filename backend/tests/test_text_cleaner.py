"""Unit tests for the text cleaning service."""

from app.services.text_cleaner import clean_resume_text


def test_clean_resume_text_normalizes_whitespace_and_line_breaks():
    raw = "Line 1   with   spaces\r\n\r\n\r\n\r\nLine 2\t\twith tabs\u00a0here\rLine 3\u200b"
    cleaned = clean_resume_text(raw)
    assert cleaned == "Line 1 with spaces\n\nLine 2 with tabs here\nLine 3"


def test_clean_resume_text_preserves_technical_terms_and_punctuation():
    raw = "  Skills:  C++, C#, .NET, Node.js, Python 3.11+  \n  Dates: 2020-2024 (01/2023)  "
    cleaned = clean_resume_text(raw)
    assert "C++" in cleaned
    assert "C#" in cleaned
    assert ".NET" in cleaned
    assert "Node.js" in cleaned
    assert "Python 3.11+" in cleaned
    assert "2020-2024 (01/2023)" in cleaned


def test_clean_resume_text_empty_input():
    assert clean_resume_text("") == ""
    assert clean_resume_text("   \n\n\t  ") == ""
