"""Deterministic, rule-based resume section detection."""

from dataclasses import dataclass, field

from app.services.text_cleaner import clean_resume_text
from app.utils.heading_patterns import match_section_heading


@dataclass
class SectionLine:
    """A single line of text paired with its 1-based source page number."""

    page_number: int
    text: str


@dataclass
class DetectedSection:
    """A detected resume section with page boundaries and content."""

    section_name: str
    section_order: int
    page_start: int
    page_end: int
    word_count: int
    content: str
    lines: list[SectionLine] = field(default_factory=list, repr=False)


def detect_sections(
    pages: list[tuple[int, str]],
    fallback_text: str = "",
) -> list[DetectedSection]:
    """Detect resume sections deterministically from page-level text.

    Args:
        pages: Ordered list of ``(page_number, page_text)`` tuples.
        fallback_text: Used as a single page if ``pages`` is empty.

    Returns:
        Ordered list of ``DetectedSection`` objects. Unclassified content
        (e.g., header/contact info or text without headings) is grouped under ``Other``.
    """
    normalized_pages: list[tuple[int, str]] = []
    if pages:
        for page_num, raw_text in sorted(pages, key=lambda p: p[0]):
            cleaned = clean_resume_text(raw_text)
            if cleaned:
                normalized_pages.append((page_num, cleaned))
    elif fallback_text.strip():
        cleaned = clean_resume_text(fallback_text)
        if cleaned:
            normalized_pages.append((1, cleaned))

    if not normalized_pages:
        return []

    raw_sections: list[tuple[str, list[SectionLine]]] = []
    current_name = "Other"
    current_lines: list[SectionLine] = []

    for page_num, page_text in normalized_pages:
        for line in page_text.split("\n"):
            heading_match = match_section_heading(line)
            if heading_match is not None:
                new_section_name, inline_remainder = heading_match
                if current_lines:
                    raw_sections.append((current_name, current_lines))
                    current_lines = []
                current_name = new_section_name
                if inline_remainder:
                    current_lines.append(SectionLine(page_number=page_num, text=inline_remainder))
            else:
                current_lines.append(SectionLine(page_number=page_num, text=line))

    if current_lines:
        raw_sections.append((current_name, current_lines))

    detected: list[DetectedSection] = []
    order = 1
    for sec_name, sec_lines in raw_sections:
        content = "\n".join(line.text for line in sec_lines).strip()
        if not content:
            continue
        page_numbers = [line.page_number for line in sec_lines]
        word_count = len(content.split())
        detected.append(
            DetectedSection(
                section_name=sec_name,
                section_order=order,
                page_start=min(page_numbers),
                page_end=max(page_numbers),
                word_count=word_count,
                content=content,
                lines=sec_lines,
            )
        )
        order += 1

    return detected
