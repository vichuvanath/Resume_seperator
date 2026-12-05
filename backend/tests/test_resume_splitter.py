"""Unit and integration tests for automatic single vs. multi-resume PDF splitting."""

import pymupdf
from fastapi.testclient import TestClient

from app.services.resume_splitter import split_resumes_from_pages


def _make_pdf(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    b = doc.tobytes()
    doc.close()
    return b


def test_single_resume_pdf_is_not_split():
    pages = [
        (
            1,
            "Jane Doe\njane@example.com\n\n"
            "PROFESSIONAL SUMMARY\n"
            "Senior Python backend engineer.\n\n"
            "TECHNICAL SKILLS\n"
            "Python, FastAPI, PostgreSQL\n\n"
            "WORK EXPERIENCE\n"
            "Backend Developer at Acme Corp\n\n"
            "EDUCATION\n"
            "B.S. Computer Science",
        )
    ]
    resumes = split_resumes_from_pages(pages)
    assert len(resumes) == 1
    assert resumes[0].candidate_label == "Jane Doe"


def test_multi_resume_pdf_with_repeated_summaries_is_split():
    pages = [
        (
            1,
            "Aarav Sharma\n"
            "Professional Summary\n"
            "Backend developer with a strong foundation in Java and API development.\n"
            "Skills\n"
            "Java, Spring Boot, PostgreSQL\n\n"
            "Priya Nair\n"
            "Professional Summary\n"
            "Entry-level Python developer with backend development and REST APIs.\n"
            "Skills\n"
            "Python, FastAPI, SQL\n\n"
            "Rohan Verma\n"
            "Professional Summary\n"
            "Frontend developer focused on accessible, responsive interfaces.\n"
            "Skills\n"
            "React, TypeScript, CSS",
        )
    ]
    resumes = split_resumes_from_pages(pages)
    assert len(resumes) == 3
    assert resumes[0].candidate_label == "Aarav Sharma"
    assert resumes[1].candidate_label == "Priya Nair"
    assert resumes[2].candidate_label == "Rohan Verma"
    assert "Java" in resumes[0].full_text
    assert "Python" in resumes[1].full_text
    assert "React" in resumes[2].full_text


def test_multi_resume_pdf_with_contact_blocks_is_split():
    pages = [
        (
            1,
            "Alice Smith\nalice@example.com | +1-555-0101\n"
            "Skills: Python, FastAPI\n"
            "Education: B.S. CS\n",
        ),
        (
            2,
            "Bob Jones\nbob@example.com | +1-555-0202\n"
            "Skills: React, CSS\n"
            "Education: B.A. Design\n",
        ),
    ]
    resumes = split_resumes_from_pages(pages)
    assert len(resumes) == 2
    assert resumes[0].candidate_label == "Alice Smith"
    assert resumes[1].candidate_label == "Bob Jones"


def test_upload_multi_resume_pdf_creates_separate_candidates_and_search_separates_them(
    client: TestClient,
):
    pdf_bytes = _make_pdf(
        [
            "Alice Backend\n"
            "Professional Summary\n"
            "Backend developer specializing in Python, FastAPI, and PostgreSQL.\n"
            "Skills\n"
            "Python, FastAPI, PostgreSQL",
            "Bob Frontend\n"
            "Professional Summary\n"
            "Frontend developer specializing in React, TypeScript, and CSS.\n"
            "Skills\n"
            "React, TypeScript, CSS",
        ]
    )

    up = client.post(
        "/resumes/upload",
        files={"file": ("bundle.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    up_data = up.json()
    assert up_data["total_resumes_detected"] == 2
    assert len(up_data["candidate_ids"]) == 2

    # Re-uploading same multi-resume bundle must still be rejected as duplicate
    dup = client.post(
        "/resumes/upload",
        files={"file": ("bundle_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup.status_code == 409

    # Process all separated candidates
    proc = client.post("/resumes/process-all")
    assert proc.status_code == 200
    assert proc.json()["succeeded"] == 2

    # Keyword search for backend must return ONLY Alice Backend, not Bob Frontend
    kw = client.post("/search/keyword", json={"query": "backend developer Python FastAPI", "top_k": 5})
    assert kw.status_code == 200
    kw_data = kw.json()
    assert kw_data["total_candidates"] == 1
    assert "Alice Backend" in kw_data["results"][0]["original_filename"]
