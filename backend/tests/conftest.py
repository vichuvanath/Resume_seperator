"""Pytest fixtures for Stage 1 & Stage 2 Resume Processing tests (ChromaDB-only)."""

import shutil
import uuid
from collections.abc import Generator
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.vector_store import VectorStoreService, get_vector_store

_TEST_TMP_ROOT = Path(__file__).resolve().parent / ".test_tmp"


def build_pdf_bytes(
    pages_text: list[str],
    password: str | None = None,
) -> bytes:
    """Create a real PDF document in memory using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)

    if password:
        perm = pymupdf.PDF_PERM_ACCESSIBILITY
        encrypt_meth = pymupdf.PDF_ENCRYPT_AES_256
        pdf_bytes = doc.tobytes(
            encryption=encrypt_meth,
            owner_pw=password,
            user_pw=password,
            permissions=perm,
        )
    else:
        pdf_bytes = doc.tobytes()

    doc.close()
    return pdf_bytes


@pytest.fixture(scope="session")
def shared_embedder() -> EmbeddingService:
    """Load the local all-MiniLM-L6-v2 model once per test session (offline)."""
    return EmbeddingService(local_files_only=True)


@pytest.fixture()
def local_tmp_dir() -> Generator[Path, None, None]:
    """Provide a writable local temporary directory under tests/.test_tmp."""
    _TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = _TEST_TMP_ROOT / f"run_{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


@pytest.fixture()
def vector_store(local_tmp_dir: Path) -> Generator[VectorStoreService, None, None]:
    """Provide an isolated persistent ChromaDB store per test."""
    chroma_dir = local_tmp_dir / "chroma_test_data"
    store = VectorStoreService(persist_dir=str(chroma_dir))
    yield store


@pytest.fixture()
def client(
    vector_store: VectorStoreService,
    shared_embedder: EmbeddingService,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated ChromaDB store."""
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    app.dependency_overrides[get_embedding_service] = lambda: shared_embedder
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def sample_resume_pdf() -> bytes:
    """Single-page PDF resume with sections, technical terms, punctuation, and dates."""
    return build_pdf_bytes(
        [
            "Jane Doe\n"
            "Senior Backend Engineer | jane.doe@example.com | +1-555-0100\n\n"
            "PROFESSIONAL SUMMARY\n"
            "Backend engineer with 6+ years building distributed Python APIs and data pipelines.\n\n"
            "TECHNICAL SKILLS\n"
            "Python 3.11, FastAPI, ChromaDB, C++, C#, Node.js, Docker, Kubernetes\n\n"
            "WORK EXPERIENCE\n"
            "Acme Corp (2020-2024)\n"
            "Designed high-throughput REST services and search ingestion workflows.\n\n"
            "EDUCATION\n"
            "B.S. in Computer Science, State University (2014-2018)"
        ]
    )


@pytest.fixture()
def multipage_resume_pdf() -> bytes:
    """Three-page PDF resume with multiple sections and an empty middle page."""
    return build_pdf_bytes(
        [
            "John Smith\n\n"
            "OBJECTIVE\n"
            "Seeking a senior machine learning systems engineering role.\n\n"
            "SKILLS\n"
            "Python, PyMuPDF, SentenceTransformers, FastAPI",
            "",
            "PROJECTS\n"
            "Resume Search Engine - Built local semantic chunking and vector indexing.\n\n"
            "EDUCATION\n"
            "B.S. Computer Science, 2018-2022",
        ]
    )


@pytest.fixture()
def blank_scanned_pdf() -> bytes:
    """Valid PDF with one blank page (simulates scanned PDF with no extractable text)."""
    return build_pdf_bytes([""])


@pytest.fixture()
def password_protected_pdf() -> bytes:
    """Password-protected PDF fixture."""
    return build_pdf_bytes(["Confidential Resume"], password="secret123")


@pytest.fixture()
def corrupted_pdf() -> bytes:
    """Bytes with a PDF header followed by corrupted content."""
    return b"%PDF-1.4\n1 0 obj\n<< /Corrupted /Data \x00\xff\xfe"
