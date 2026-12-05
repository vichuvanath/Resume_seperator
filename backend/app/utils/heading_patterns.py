"""Deterministic heading dictionaries, normalization, and regex matching for resume sections."""

import re
from typing import Optional

# Canonical section names mapped to recognized heading variations (all lowercase).
SECTION_HEADING_SYNONYMS: dict[str, set[str]] = {
    "Professional Summary": {
        "professional summary",
        "summary",
        "executive summary",
        "career summary",
        "profile",
        "professional profile",
        "candidate profile",
        "about me",
        "overview",
    },
    "Objective": {
        "objective",
        "career objective",
        "job objective",
        "professional objective",
        "career goal",
        "statement of purpose",
    },
    "Technical Skills": {
        "technical skills",
        "technical proficiencies",
        "tech stack",
        "technologies",
        "tools and technologies",
        "tools & technologies",
        "programming languages",
        "core technical skills",
        "it skills",
    },
    "Skills": {
        "skills",
        "key skills",
        "core skills",
        "core competencies",
        "competencies",
        "areas of expertise",
        "expertise",
        "skills & abilities",
        "skills and abilities",
    },
    "Professional Experience": {
        "professional experience",
        "relevant experience",
        "industry experience",
        "consulting experience",
    },
    "Work Experience": {
        "work experience",
        "experience",
        "employment history",
        "work history",
        "career history",
        "employment",
        "professional background",
    },
    "Internships": {
        "internships",
        "internship",
        "internship experience",
        "industrial training",
        "apprenticeships",
    },
    "Education": {
        "education",
        "educational background",
        "educational qualifications",
        "academic background",
        "academic qualifications",
        "qualifications",
        "academics",
        "degrees",
    },
    "Projects": {
        "projects",
        "key projects",
        "selected projects",
        "personal projects",
        "academic projects",
        "software projects",
        "major projects",
    },
    "Certifications": {
        "certifications",
        "certification",
        "licenses & certifications",
        "licenses and certifications",
        "certificates",
        "licenses",
        "training & certifications",
        "professional certifications",
    },
    "Achievements": {
        "achievements",
        "key achievements",
        "accomplishments",
        "awards",
        "awards & achievements",
        "honors & awards",
        "honors and awards",
        "recognition",
    },
    "Publications": {
        "publications",
        "research publications",
        "papers",
        "research papers",
        "published works",
        "articles",
    },
}

# Build reverse lookup: normalized heading -> canonical section name
_HEADING_LOOKUP: dict[str, str] = {
    variant: canonical
    for canonical, variants in SECTION_HEADING_SYNONYMS.items()
    for variant in variants
}

# Pre-compile regexes for cleaning candidate heading lines
_LEADING_DECORATION_RE = re.compile(r"^[\s#*\-•●▪◦\d.)\]]+")
_TRAILING_DECORATION_RE = re.compile(r"[:\-–—_|\s]+$")
_MULTI_SPACE_RE = re.compile(r"\s+")
_INLINE_COLON_RE = re.compile(r"^([A-Za-z][A-Za-z &/\-]{1,45}?)\s*:\s+(.+)$")


def normalize_heading_candidate(line: str) -> str:
    """Normalize a potential heading line for dictionary matching."""
    cleaned = _LEADING_DECORATION_RE.sub("", line.strip())
    cleaned = _TRAILING_DECORATION_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.lower()


def match_section_heading(line: str) -> Optional[tuple[str, str]]:
    """Match a line against known resume section headings.

    Returns ``(canonical_section_name, inline_remainder)`` if matched, or ``None``.
    ``inline_remainder`` is non-empty when the heading uses an inline colon format
    such as ``Skills: Python, FastAPI, Docker``.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return None

    # First check inline colon form (e.g., "Skills: Python, FastAPI")
    inline_match = _INLINE_COLON_RE.match(stripped)
    if inline_match:
        heading_part = normalize_heading_candidate(inline_match.group(1))
        if heading_part in _HEADING_LOOKUP:
            return _HEADING_LOOKUP[heading_part], inline_match.group(2).strip()

    # Reject lines that look like full prose sentences ending with a period
    if stripped.endswith(".") and len(stripped.split()) > 3:
        return None

    normalized = normalize_heading_candidate(stripped)
    if not normalized or len(normalized.split()) > 6:
        return None

    canonical = _HEADING_LOOKUP.get(normalized)
    if canonical:
        return canonical, ""

    return None
