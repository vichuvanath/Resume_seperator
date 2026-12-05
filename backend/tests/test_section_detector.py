"""Unit tests for deterministic rule-based resume section detection."""

from app.services.section_detector import detect_sections


def test_detects_standard_and_variant_headings():
    pages = [
        (
            1,
            "Alice Johnson\nalice@example.com\n\n"
            "Career Summary:\nExperienced platform engineer.\n\n"
            "Tech Stack: Python, FastAPI, Docker\n\n"
            "1. Employment History\nSenior Dev at CloudCo (2021-2025)\n\n"
            "Academic Qualifications\nM.S. Computer Science\n\n"
            "Licenses & Certifications\nAWS Solutions Architect\n\n"
            "Key Achievements\nWon 2023 Hackathon\n\n"
            "Research Publications\nPaper on Distributed Systems\n\n"
            "Industrial Training\nSummer Intern at DataCorp",
        )
    ]
    sections = detect_sections(pages)
    names = [s.section_name for s in sections]
    assert names == [
        "Other",
        "Professional Summary",
        "Technical Skills",
        "Work Experience",
        "Education",
        "Certifications",
        "Achievements",
        "Publications",
        "Internships",
    ]
    assert "Python, FastAPI, Docker" in sections[2].content


def test_handles_multipage_sections_and_page_spans():
    pages = [
        (1, "WORK EXPERIENCE\nRole 1 at Company A"),
        (2, "Role 2 at Company B\n\nPROJECTS\nProject Alpha"),
    ]
    sections = detect_sections(pages)
    assert len(sections) == 2
    assert sections[0].section_name == "Work Experience"
    assert sections[0].page_start == 1
    assert sections[0].page_end == 2
    assert sections[1].section_name == "Projects"
    assert sections[1].page_start == 2
    assert sections[1].page_end == 2


def test_handles_resume_without_headings_as_other():
    pages = [(1, "Experienced software developer working on backend APIs and databases.")]
    sections = detect_sections(pages)
    assert len(sections) == 1
    assert sections[0].section_name == "Other"
    assert "backend APIs" in sections[0].content


def test_ignores_prose_sentences_containing_heading_words():
    pages = [
        (
            1,
            "PROFESSIONAL SUMMARY\n"
            "I have strong work experience in Python and machine learning.",
        )
    ]
    sections = detect_sections(pages)
    assert len(sections) == 1
    assert sections[0].section_name == "Professional Summary"
