"""Integration tests for Stage 1 Resume endpoints backed by ChromaDB."""

import uuid

from fastapi.testclient import TestClient

from app.services.vector_store import VectorStoreService


def test_single_pdf_upload_and_persistence(
    client: TestClient,
    vector_store: VectorStoreService,
    sample_resume_pdf: bytes,
):
    response = client.post(
        "/resumes/upload",
        files={"file": ("jane_doe.pdf", sample_resume_pdf, "application/pdf")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["original_filename"] == "jane_doe.pdf"
    assert data["extraction_status"] == "completed"
    assert data["total_pages"] == 1
    assert len(data["file_hash"]) == 64

    stored = vector_store.get_resume(data["candidate_id"], include_pages=True)
    assert stored is not None
    assert stored.original_filename == "jane_doe.pdf"
    assert "Jane Doe" in stored.extracted_text
    assert "C++" in stored.cleaned_text
    assert len(stored.pages) == 1
    assert stored.pages[0].page_number == 1


def test_multipage_pdf_upload_and_retrieval(
    client: TestClient,
    multipage_resume_pdf: bytes,
):
    upload_resp = client.post(
        "/resumes/upload",
        files={"file": ("john_smith.pdf", multipage_resume_pdf, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    candidate_id = upload_resp.json()["candidate_id"]
    assert upload_resp.json()["total_pages"] == 3

    detail_resp = client.get(f"/resumes/{candidate_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["total_pages"] == 3
    assert len(detail["pages"]) == 3
    assert detail["pages"][0]["page_number"] == 1
    assert detail["pages"][1]["page_text"].strip() == ""
    assert "Education" in detail["pages"][2]["page_text"] or "EDUCATION" in detail["pages"][2]["page_text"]

    text_resp = client.get(f"/resumes/{candidate_id}/text")
    assert text_resp.status_code == 200
    text_data = text_resp.json()
    assert len(text_data["pages"]) == 3
    assert "John Smith" in text_data["cleaned_text"]


def test_bulk_upload_handles_mixed_valid_and_invalid_files(
    client: TestClient,
    sample_resume_pdf: bytes,
    multipage_resume_pdf: bytes,
    corrupted_pdf: bytes,
):
    response = client.post(
        "/resumes/bulk-upload",
        files=[
            ("files", ("resume1.pdf", sample_resume_pdf, "application/pdf")),
            ("files", ("resume2.pdf", multipage_resume_pdf, "application/pdf")),
            ("files", ("bad.pdf", corrupted_pdf, "application/pdf")),
            ("files", ("notes.txt", b"hello", "text/plain")),
        ],
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["total_files"] == 4
    assert payload["succeeded"] == 2
    assert payload["failed"] == 2


def test_duplicate_upload_returns_409(
    client: TestClient,
    sample_resume_pdf: bytes,
):
    first = client.post(
        "/resumes/upload",
        files={"file": ("resume.pdf", sample_resume_pdf, "application/pdf")},
    )
    assert first.status_code == 201

    duplicate = client.post(
        "/resumes/upload",
        files={"file": ("resume_copy.pdf", sample_resume_pdf, "application/pdf")},
    )
    assert duplicate.status_code == 409
    assert "Duplicate resume detected" in duplicate.json()["detail"]


def test_empty_file_rejected(client: TestClient):
    response = client.post(
        "/resumes/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert response.status_code == 400


def test_invalid_file_format_rejected(client: TestClient):
    resp_txt = client.post(
        "/resumes/upload",
        files={"file": ("resume.txt", b"Plain text resume", "text/plain")},
    )
    assert resp_txt.status_code == 415

    resp_fake_pdf = client.post(
        "/resumes/upload",
        files={"file": ("fake.pdf", b"Not actually a PDF", "application/pdf")},
    )
    assert resp_fake_pdf.status_code == 400


def test_corrupted_pdf_returns_422(client: TestClient, corrupted_pdf: bytes):
    response = client.post(
        "/resumes/upload",
        files={"file": ("corrupted.pdf", corrupted_pdf, "application/pdf")},
    )
    assert response.status_code == 422


def test_password_protected_pdf_returns_422(
    client: TestClient,
    password_protected_pdf: bytes,
):
    response = client.post(
        "/resumes/upload",
        files={"file": ("locked.pdf", password_protected_pdf, "application/pdf")},
    )
    assert response.status_code == 422


def test_scanned_pdf_without_text_marked_ocr_required(
    client: TestClient,
    blank_scanned_pdf: bytes,
):
    response = client.post(
        "/resumes/upload",
        files={"file": ("scanned.pdf", blank_scanned_pdf, "application/pdf")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["extraction_status"] == "ocr_required"
    assert data["total_pages"] == 1


def test_list_and_delete_candidate(
    client: TestClient,
    vector_store: VectorStoreService,
    sample_resume_pdf: bytes,
):
    upload = client.post(
        "/resumes/upload",
        files={"file": ("candidate.pdf", sample_resume_pdf, "application/pdf")},
    )
    candidate_id = upload.json()["candidate_id"]

    list_resp = client.get("/resumes")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] == 1
    assert list_data["candidates"][0]["id"] == candidate_id

    del_resp = client.delete(f"/resumes/{candidate_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/resumes/{candidate_id}").status_code == 404
    assert vector_store.get_resume(candidate_id) is None


def test_get_nonexistent_candidate_returns_404(client: TestClient):
    missing_id = uuid.uuid4()
    assert client.get(f"/resumes/{missing_id}").status_code == 404
    assert client.get(f"/resumes/{missing_id}/text").status_code == 404
    assert client.delete(f"/resumes/{missing_id}").status_code == 404
