"""Deterministic rule-based splitter for PDFs containing multiple resumes."""

import re
from dataclasses import dataclass

from app.utils.heading_patterns import match_section_heading

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s\-().]*)?(?:\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4})")
_YEAR_RANGE_RE = re.compile(r"^\(?[12]\d{3}\s*[-–/]\s*[12]\d{3}\)?$")
_EXPLICIT_RESUME_MARKER_RE = re.compile(
    r"^(?:resume|curriculum\s+vitae|cv|candidate)\s*(?:#|\d+|:)?$",
    re.IGNORECASE,
)
_HORIZONTAL_RULE_RE = re.compile(r"^[\s\-_=*]{5,}$")

# Sections that typically appear at the top of a resume
_TOP_SECTIONS = frozenset({"Professional Summary", "Objective"})
# Sections that indicate we are already inside a resume body
_BODY_SECTIONS = frozenset(
    {
        "Work Experience",
        "Professional Experience",
        "Education",
        "Projects",
        "Certifications",
        "Achievements",
        "Publications",
        "Internships",
        "Skills",
        "Technical Skills",
    }
)


@dataclass(frozen=True)
class SplitResume:
    """A single resume extracted from a single- or multi-resume PDF."""

    resume_index: int
    candidate_label: str
    pages: list[tuple[int, str]]
    full_text: str


def _is_contact_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or _YEAR_RANGE_RE.match(stripped):
        return False
    if _EMAIL_RE.search(stripped):
        return True
    phone_match = _PHONE_RE.search(stripped)
    if phone_match:
        digits = sum(ch.isdigit() for ch in phone_match.group(0))
        return digits >= 10
    return False


def _looks_like_header_line(line: str) -> bool:
    """Return True if a short line looks like a candidate name, title, or contact line."""
    stripped = line.strip()
    if not stripped:
        return False
    if match_section_heading(stripped) is not None:
        return False
    if len(stripped) > 85 or len(stripped.split()) > 12:
        return False
    if stripped.endswith(".") and not _EMAIL_RE.search(stripped):
        return False
    return True


def _extract_candidate_label(lines: list[tuple[int, str]], fallback_index: int) -> str:
    """Extract a readable candidate name/label from the top lines of a split resume."""
    for _page, line in lines[:6]:
        stripped = line.strip()
        if not stripped:
            continue
        if match_section_heading(stripped) is not None:
            continue
        if _EMAIL_RE.search(stripped) or _PHONE_RE.search(stripped):
            # If the name is before a separator like "Alice | alice@example.com"
            if "|" in stripped:
                left = stripped.split("|", 1)[0].strip()
                if left and len(left.split()) <= 5:
                    return left
            continue
        if _EXPLICIT_RESUME_MARKER_RE.match(stripped):
            continue
        if len(stripped.split()) <= 6 and len(stripped) <= 60:
            return stripped
    return f"Resume {fallback_index}"


def split_resumes_from_pages(pages: list[tuple[int, str]]) -> list[SplitResume]:
    """Split a multi-resume PDF's pages into individual SplitResume objects.

    Uses deterministic structural signals:
    1. Repeated top-of-resume sections (e.g. Professional Summary / Objective)
       after body sections or a previous top section.
    2. A new contact-info header (email/phone) after body sections have been seen.
    3. Explicit resume/candidate divider lines.

    If only one resume is detected, returns a single SplitResume containing all pages.
    """
    all_lines: list[tuple[int, str]] = []
    for page_num, page_text in sorted(pages, key=lambda p: p[0]):
        for raw_line in page_text.splitlines():
            all_lines.append((page_num, raw_line))

    if not all_lines:
        return []

    split_indices: list[int] = [0]
    seen_top_section = False
    seen_body_section = False
    seen_contact_in_current = False

    i = 0
    while i < len(all_lines):
        _page_num, line = all_lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 1. Explicit divider or "Candidate 2" / "Resume 2"
        if i > split_indices[-1] + 2 and (
            _HORIZONTAL_RULE_RE.match(stripped) or _EXPLICIT_RESUME_MARKER_RE.match(stripped)
        ):
            if seen_body_section or seen_top_section:
                start_idx = i + 1 if _HORIZONTAL_RULE_RE.match(stripped) else i
                if start_idx < len(all_lines) and start_idx > split_indices[-1]:
                    split_indices.append(start_idx)
                    seen_top_section = False
                    seen_body_section = False
                    seen_contact_in_current = False
                    i = start_idx + 1
                    continue

        heading_match = match_section_heading(stripped)
        if heading_match is not None:
            canonical, _ = heading_match

            # 2. Repeated top section (e.g. Professional Summary / Objective)
            if canonical in _TOP_SECTIONS and (seen_top_section or seen_body_section):
                # Walk back up to 3 contiguous header lines (name/title/contact) above this heading,
                # stopping at a blank line once we have found the candidate's header block.
                start_idx = i
                lookback = i - 1
                header_count = 0
                while lookback > split_indices[-1] and header_count < 3:
                    prev_stripped = all_lines[lookback][1].strip()
                    if not prev_stripped:
                        if header_count > 0:
                            break
                        lookback -= 1
                        continue
                    if _looks_like_header_line(prev_stripped) and "," not in prev_stripped:
                        start_idx = lookback
                        header_count += 1
                        lookback -= 1
                    else:
                        break

                if start_idx > split_indices[-1]:
                    split_indices.append(start_idx)
                    seen_top_section = True
                    seen_body_section = False
                    seen_contact_in_current = any(
                        _is_contact_line(all_lines[k][1]) for k in range(start_idx, i)
                    )
                    i += 1
                    continue

            if canonical in _TOP_SECTIONS:
                seen_top_section = True
            elif canonical in _BODY_SECTIONS:
                seen_body_section = True

            i += 1
            continue

        # 3. New contact block after body sections have been seen
        if _is_contact_line(stripped):
            if seen_body_section and seen_contact_in_current:
                # Walk back 1-2 lines for candidate name above the contact line
                start_idx = i
                lookback = i - 1
                while lookback > split_indices[-1] and (i - lookback) <= 2:
                    prev_stripped = all_lines[lookback][1].strip()
                    if not prev_stripped:
                        lookback -= 1
                        continue
                    if _looks_like_header_line(prev_stripped) and not _is_contact_line(prev_stripped):
                        start_idx = lookback
                        break
                    break

                if start_idx > split_indices[-1]:
                    split_indices.append(start_idx)
                    seen_top_section = False
                    seen_body_section = False
                    seen_contact_in_current = True
                    i += 1
                    continue
            seen_contact_in_current = True

        i += 1

    # Build SplitResume objects from split_indices
    resumes: list[SplitResume] = []
    for idx, start in enumerate(split_indices):
        end = split_indices[idx + 1] if idx + 1 < len(split_indices) else len(all_lines)
        chunk_lines = all_lines[start:end]

        # Group back into (page_number, page_text) preserving original page numbers
        page_buckets: dict[int, list[str]] = {}
        for p_num, l_text in chunk_lines:
            page_buckets.setdefault(p_num, []).append(l_text)

        resume_pages = [
            (p_num, "\n".join(p_lines).strip())
            for p_num, p_lines in sorted(page_buckets.items())
            if "\n".join(p_lines).strip()
        ]
        if not resume_pages:
            continue

        full_text = "\n\n".join(text for _, text in resume_pages).strip()
        label = _extract_candidate_label(chunk_lines, idx + 1)
        resumes.append(
            SplitResume(
                resume_index=len(resumes) + 1,
                candidate_label=label,
                pages=resume_pages,
                full_text=full_text,
            )
        )

    return resumes
