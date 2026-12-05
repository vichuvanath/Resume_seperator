"""End-to-end integration tests for Stage 3 search, filtering, and persistence."""

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.main import app
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.search_service import reset_bm25_service
from app.services.vector_store import VectorStoreService, get_vector_store


def _build_pdf_bytes(pages_text: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _upload_and_process(client: TestClient, filename: str, text: str) -> str:
    pdf_bytes = _build_pdf_bytes([text])
    up = client.post(
        "/resumes/upload",
        files={"file": (filename, pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    cid = up.json()["candidate_id"]
    proc = client.post(f"/resumes/{cid}/process")
    assert proc.status_code == 200
    return cid


def test_stage3_vector_bm25_hybrid_and_filters(client: TestClient):
    cand_python = _upload_and_process(
        client,
        "alice_python.pdf",
        "Alice Python\n\n"
        "TECHNICAL SKILLS\n"
        "Python, FastAPI, PostgreSQL, Docker\n\n"
        "WORK EXPERIENCE\n"
        "Developed REST APIs using FastAPI and PostgreSQL.\n\n"
        "PROJECTS\n"
        "Backend e-commerce application in Python.",
    )
    cand_java = _upload_and_process(
        client,
        "bob_java.pdf",
        "Bob Java\n\n"
        "TECHNICAL SKILLS\n"
        "Java, Spring Boot, MySQL\n\n"
        "WORK EXPERIENCE\n"
        "Enterprise microservices in Java and Spring Boot.",
    )

    query = "Find Python developers with FastAPI and PostgreSQL experience"

    # 1. Hybrid search
    hybrid_resp = client.post("/search/resumes", json={"query": query, "top_k": 10})
    assert hybrid_resp.status_code == 200
    hybrid_data = hybrid_resp.json()
    assert hybrid_data["retrieval_mode"] == "hybrid"
    assert hybrid_data["total_candidates"] == 2
    assert hybrid_data["results"][0]["candidate_id"] == cand_python
    assert set(hybrid_data["results"][0]["matched_skills"]) == {
        "python",
        "fastapi",
        "postgresql",
    }
    assert hybrid_data["results"][0]["relevance_score"] > hybrid_data["results"][1]["relevance_score"]
    assert "Matched skills:" in hybrid_data["results"][0]["explanation"]

    # 2. Vector-only search
    vec_resp = client.post("/search/vector", json={"query": query, "top_k": 5})
    assert vec_resp.status_code == 200
    assert vec_resp.json()["retrieval_mode"] == "vector"
    assert vec_resp.json()["results"][0]["candidate_id"] == cand_python

    # 3. BM25 keyword-only search
    kw_resp = client.post("/search/keyword", json={"query": "FastAPI PostgreSQL", "top_k": 5})
    assert kw_resp.status_code == 200
    assert kw_resp.json()["retrieval_mode"] == "keyword"
    assert kw_resp.json()["results"][0]["candidate_id"] == cand_python

    # 4. Section filtering (only projects)
    sec_resp = client.post(
        "/search/resumes",
        json={"query": "Python e-commerce", "top_k": 5, "filters": {"sections": ["projects"]}},
    )
    assert sec_resp.status_code == 200
    assert sec_resp.json()["total_candidates"] == 1
    assert sec_resp.json()["results"][0]["matching_sections"] == ["Projects"]

    # 5. Candidate-specific filtering
    cand_filter_resp = client.post(
        "/search/resumes",
        json={"query": "Python", "top_k": 5, "filters": {"candidate_ids": [cand_java]}},
    )
    assert cand_filter_resp.status_code == 200
    for res in cand_filter_resp.json()["results"]:
        assert res["candidate_id"] == cand_java

    # 6. GET /search/candidates/{candidate_id}
    cand_detail = client.get(f"/search/candidates/{cand_python}")
    assert cand_detail.status_code == 200
    assert cand_detail.json()["total_chunks"] >= 3

    # 7. Rebuild index & health check
    rebuild_resp = client.post("/search/rebuild-index")
    assert rebuild_resp.status_code == 200
    assert rebuild_resp.json()["indexed_candidates"] == 2

    health_resp = client.get("/search/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["chromadb_status"] == "connected"
    assert "ready" in health["embedding_model_status"]
    assert "ready" in health["bm25_index_status"]
    assert health["indexed_candidates"] == 2


def test_empty_results_and_invalid_query_input(client: TestClient):
    _upload_and_process(client, "only.pdf", "TECHNICAL SKILLS\nPython, FastAPI")

    empty_kw = client.post("/search/keyword", json={"query": "COBOL Mainframe", "top_k": 5})
    assert empty_kw.status_code == 200
    assert empty_kw.json()["total_candidates"] == 0
    assert empty_kw.json()["results"] == []

    invalid_empty = client.post("/search/resumes", json={"query": "   ", "top_k": 5})
    assert invalid_empty.status_code == 422


def test_search_works_after_restart_persistence(
    local_tmp_dir: Path,
    shared_embedder: EmbeddingService,
):
    persist_dir = str(local_tmp_dir / "restart_search_chroma")

    # Boot 1: Upload and process
    store1 = VectorStoreService(persist_dir=persist_dir)
    reset_bm25_service()
    app.dependency_overrides[get_vector_store] = lambda: store1
    app.dependency_overrides[get_embedding_service] = lambda: shared_embedder
    with TestClient(app) as client1:
        cid = _upload_and_process(
            client1,
            "persisted_dev.pdf",
            "TECHNICAL SKILLS\nPython, FastAPI, ChromaDB",
        )
    app.dependency_overrides.clear()
    del store1

    # Boot 2: Simulate restart with fresh VectorStoreService and reset BM25 singleton
    store2 = VectorStoreService(persist_dir=persist_dir)
    reset_bm25_service()
    app.dependency_overrides[get_vector_store] = lambda: store2
    app.dependency_overrides[get_embedding_service] = lambda: shared_embedder
    with TestClient(app) as client2:
        resp = client2.post("/search/resumes", json={"query": "FastAPI ChromaDB", "top_k": 5})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_candidates"] == 1
        assert data["results"][0]["candidate_id"] == cid
    app.dependency_overrides.clear()
