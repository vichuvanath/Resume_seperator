"""Basic text preprocessing for extracted resume text."""

import re

# Matches horizontal whitespace (spaces, tabs, non-breaking spaces, etc.)
_HORIZONTAL_WHITESPACE_RE = re.compile(r"[^\S\n]+")
# Matches 3 or more consecutive newlines (i.e. 2+ blank lines)
_MULTIPLE_BLANK_LINES_RE = re.compile(r"\n{3,}")
# Zero-width and BOM characters that commonly appear in PDFs
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def clean_resume_text(raw_text: str) -> str:
    """Normalize whitespace and line breaks while preserving punctuation and domain tokens.

    Operations performed:
    - Remove zero-width / BOM characters.
    - Normalize CRLF and CR line endings to LF.
    - Collapse repeated horizontal whitespace within each line to a single space.
    - Strip leading/trailing whitespace from each line.
    - Collapse multiple consecutive blank lines to a single blank line.

    Does NOT perform stemming, lemmatization, punctuation stripping, or chunking.
    """
    if not raw_text:
        return ""

    text = _ZERO_WIDTH_RE.sub("", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    cleaned_lines = [
        _HORIZONTAL_WHITESPACE_RE.sub(" ", line).strip()
        for line in text.split("\n")
    ]

    normalized = "\n".join(cleaned_lines)
    normalized = _MULTIPLE_BLANK_LINES_RE.sub("\n\n", normalized)
    return normalized.strip()
