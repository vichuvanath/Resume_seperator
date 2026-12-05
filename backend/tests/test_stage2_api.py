"""Integration tests for Stage 2 API endpoints: processing, sections, chunks, and deletion."""

from fastapi.testclient import TestClient


def test_process_resume_sections_chunks_reprocessing_and_deletion(
    client: TestClient,
    sample_resume_pdf: bytes,
):
    # 1. Upload resume (Stage 1)
    upload_resp = client.post(
        "/resumes/upload",
        files={"file": ("jane_doe.pdf", sample_resume_pdf, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    candidate_id = upload_resp.json()["candidate_id"]

    # 2. Inspect detected sections
    sections_resp = client.get(f"/resumes/{candidate_id}/sections")
    assert sections_resp.status_code == 200
    sections_data = sections_resp.json()
    assert sections_data["total_sections"] >= 4
    section_names = [s["section_name"] for s in sections_data["sections"]]
    assert "Professional Summary" in section_names
    assert "Technical Skills" in section_names
    assert "Work Experience" in section_names
    assert "Education" in section_names

    # 3. Process resume into chunks & ChromaDB vectors
    proc_resp = client.post(f"/resumes/{candidate_id}/process")
    assert proc_resp.status_code == 200
    proc_data = proc_resp.json()
    assert proc_data["embedding_dimension"] == 384
    assert proc_data["collection_name"] == "resume_chunks"
    first_chunk_count = proc_data["total_chunks"]
    assert first_chunk_count >= 4

    # 4. Reprocess and verify no duplicate chunks are created
    reproc_resp = client.post(f"/resumes/{candidate_id}/process")
    assert reproc_resp.status_code == 200
    assert reproc_resp.json()["total_chunks"] == first_chunk_count

    # 5. Retrieve all chunks via metadata filtering
    chunks_resp = client.get(f"/resumes/{candidate_id}/chunks")
    assert chunks_resp.status_code == 200
    chunks_data = chunks_resp.json()
    assert chunks_data["total_chunks"] == first_chunk_count
    first_chunk = chunks_data["chunks"][0]
    assert first_chunk["embedding_dimension"] == 384
    assert first_chunk["metadata"]["candidate_id"] == candidate_id

    # 6. Retrieve a specific chunk by ID
    chunk_id = first_chunk["chunk_id"]
    single_chunk_resp = client.get(f"/resumes/{candidate_id}/chunks/{chunk_id}")
    assert single_chunk_resp.status_code == 200
    assert single_chunk_resp.json()["chunk_id"] == chunk_id

    # 7. Delete candidate and verify chunks are also removed
    del_resp = client.delete(f"/resumes/{candidate_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/resumes/{candidate_id}/chunks").status_code == 404


def test_process_all_handles_eligible_and_ocr_required_resumes(
    client: TestClient,
    sample_resume_pdf: bytes,
    blank_scanned_pdf: bytes,
):
    client.post(
        "/resumes/upload",
        files={"file": ("valid.pdf", sample_resume_pdf, "application/pdf")},
    )
    client.post(
        "/resumes/upload",
        files={"file": ("scanned.pdf", blank_scanned_pdf, "application/pdf")},
    )

    resp = client.post("/resumes/process-all")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_resumes"] == 2
    assert data["succeeded"] == 1
    assert data["failed"] == 1
