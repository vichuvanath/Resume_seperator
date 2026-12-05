"""Text splitting and vector similarity utilities for semantic chunking."""

import math
import re
from dataclasses import dataclass

# Split on sentence-ending punctuation followed by whitespace and a likely sentence start
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'•\-])")


@dataclass(frozen=True)
class TextUnit:
    """An atomic paragraph or sentence unit with page provenance."""

    text: str
    page_start: int
    page_end: int
    word_count: int


def count_words(text: str) -> int:
    """Count whitespace-delimited words in text."""
    return len(text.split()) if text else 0


def split_sentences(text: str) -> list[str]:
    """Split text at sentence boundaries without splitting words."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip()]
    return parts if parts else [stripped]


def split_oversized_unit_by_words(unit: TextUnit, max_words: int) -> list[TextUnit]:
    """Fallback splitter for a single sentence exceeding max_words, splitting only at word boundaries."""
    words = unit.text.split()
    if len(words) <= max_words:
        return [unit]

    result: list[TextUnit] = []
    for start in range(0, len(words), max_words):
        slice_words = words[start : start + max_words]
        result.append(
            TextUnit(
                text=" ".join(slice_words),
                page_start=unit.page_start,
                page_end=unit.page_end,
                word_count=len(slice_words),
            )
        )
    return result


def take_trailing_words(text: str, num_words: int) -> str:
    """Return up to the last ``num_words`` whole words from text."""
    if num_words <= 0 or not text:
        return ""
    words = text.split()
    if not words:
        return ""
    return " ".join(words[-num_words:])


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
