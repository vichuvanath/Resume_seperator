"""Business logic for Stage 1 ingestion and Stage 2 sectioning, chunking, and vector storage."""

import uuid
from typing import Optional
from uuid import UUID

from app.config import settings
from app.schemas import (
    BulkProcessItemResult,
    BulkProcessResponse,
    BulkUploadItemResult,
    CandidateChunksResponse,
    CandidateDetailResponse,
    CandidateListItem,
    CandidateListResponse,
    CandidateSectionsResponse,
    CandidateTextPage,
    CandidateTextResponse,
    ChunkMetadataResponse,
    ChunkResponse,
    DetectedSectionResponse,
    ExtractionStatus,
    ProcessResumeResponse,
    ResumePageResponse,
    ResumeUploadResponse,
)
from app.services.chunker import chunk_sections
from app.services.embedding_service import EmbeddingService
from app.services.pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    PDFExtractionError,
    PasswordProtectedPDFError,
    extract_text_from_pdf,
)
from app.services.resume_splitter import split_resumes_from_pages
from app.services.section_detector import DetectedSection, detect_sections
from app.services.text_cleaner import clean_resume_text
from app.services.vector_store import StoredResume, VectorStoreService
from app.utils.file_validation import (
    FileValidationError,
    compute_sha256,
    validate_pdf_upload,
)


class DuplicateResumeError(Exception):
    """Raised when a resume with the same SHA-256 hash already exists."""

    def __init__(self, file_hash: str, existing_candidate_id: Optional[str] = None) -> None:
        self.file_hash = file_hash
        self.existing_candidate_id = existing_candidate_id
        msg = f"Duplicate resume detected (SHA-256: {file_hash})."
        if existing_candidate_id:
            msg += f" Existing candidate ID: {existing_candidate_id}."
        super().__init__(msg)


class CandidateNotFoundError(Exception):
    """Raised when a requested candidate ID does not exist."""

    def __init__(self, candidate_id: UUID | str) -> None:
        self.candidate_id = str(candidate_id)
        super().__init__(f"Candidate '{candidate_id}' not found.")


class ChunkNotFoundError(Exception):
    """Raised when a requested chunk ID does not exist for a candidate."""

    def __init__(self, candidate_id: UUID | str, chunk_id: str) -> None:
        super().__init__(f"Chunk '{chunk_id}' not found for candidate '{candidate_id}'.")


class ResumeNotProcessableError(Exception):
    """Raised when a resume has no extractable text (e.g., requires OCR)."""


# ------------------------------------------------------------------
# Stage 1 Operations (Backed by ChromaDB)
# ------------------------------------------------------------------


def process_and_store_resume(
    store: VectorStoreService,
    filename: Optional[str],
    content_type: Optional[str],
    content: bytes,
) -> ResumeUploadResponse:
    """Validate a PDF, extract and clean its text, and persist candidate & pages in ChromaDB."""
    clean_filename = validate_pdf_upload(
        filename=filename,
        content_type=content_type,
        content=content,
        max_file_size_bytes=settings.max_file_size_bytes,
    )

    file_hash = compute_sha256(content)
    existing_id = store.get_resume_id_by_hash(file_hash)
    if existing_id is None:
        # Also check if this PDF was previously uploaded as a multi-resume bundle
        existing_id = store.get_resume_id_by_hash(compute_sha256(f"{file_hash}::resume::1".encode()))
    if existing_id is not None:
        raise DuplicateResumeError(file_hash=file_hash, existing_candidate_id=existing_id)

    extraction = extract_text_from_pdf(content)
    raw_pages = [(page.page_number, page.page_text) for page in extraction.pages]

    if not extraction.has_extractable_text:
        candidate_id = str(uuid.uuid4())
        stored = store.save_resume(
            candidate_id=candidate_id,
            original_filename=clean_filename,
            file_hash=file_hash,
            extraction_status=ExtractionStatus.OCR_REQUIRED.value,
            total_pages=extraction.total_pages,
            extracted_text=extraction.full_text,
            cleaned_text="",
            pages=raw_pages,
        )
        return ResumeUploadResponse(
            candidate_id=UUID(stored.id),
            candidate_ids=[UUID(stored.id)],
            total_resumes_detected=1,
            original_filename=stored.original_filename,
            file_hash=stored.file_hash,
            extraction_status=stored.extraction_status,
            total_pages=stored.total_pages,
            message=(
                "Resume uploaded, but no extractable text was found. "
                "Marked as 'ocr_required' for future OCR processing."
            ),
        )

    split_resumes = split_resumes_from_pages(raw_pages)
    if len(split_resumes) <= 1:
        cleaned_text = clean_resume_text(extraction.full_text)
        candidate_id = str(uuid.uuid4())
        stored = store.save_resume(
            candidate_id=candidate_id,
            original_filename=clean_filename,
            file_hash=file_hash,
            extraction_status=ExtractionStatus.COMPLETED.value,
            total_pages=extraction.total_pages,
            extracted_text=extraction.full_text,
            cleaned_text=cleaned_text,
            pages=raw_pages,
        )
        return ResumeUploadResponse(
            candidate_id=UUID(stored.id),
            candidate_ids=[UUID(stored.id)],
            total_resumes_detected=1,
            original_filename=stored.original_filename,
            file_hash=stored.file_hash,
            extraction_status=stored.extraction_status,
            total_pages=stored.total_pages,
            message="Resume uploaded and text extracted successfully.",
        )

    # Multiple resumes detected inside a single PDF: store each as a separate candidate
    created_ids: list[UUID] = []
    for item in split_resumes:
        cid = str(uuid.uuid4())
        item_hash = compute_sha256(f"{file_hash}::resume::{item.resume_index}".encode())
        item_filename = f"{clean_filename} — {item.candidate_label}"
        item_cleaned = clean_resume_text(item.full_text)
        stored = store.save_resume(
            candidate_id=cid,
            original_filename=item_filename,
            file_hash=item_hash,
            extraction_status=ExtractionStatus.COMPLETED.value,
            total_pages=len(item.pages),
            extracted_text=item.full_text,
            cleaned_text=item_cleaned,
            pages=item.pages,
        )
        created_ids.append(UUID(stored.id))

    return ResumeUploadResponse(
        candidate_id=created_ids[0],
        candidate_ids=created_ids,
        total_resumes_detected=len(created_ids),
        original_filename=clean_filename,
        file_hash=file_hash,
        extraction_status=ExtractionStatus.COMPLETED.value,
        total_pages=extraction.total_pages,
        message=(
            f"Detected and separated {len(created_ids)} resumes from '{clean_filename}'."
        ),
    )


def process_bulk_upload_item(
    store: VectorStoreService,
    filename: Optional[str],
    content_type: Optional[str],
    content: bytes,
) -> BulkUploadItemResult:
    """Process a single file within a bulk upload, capturing per-file errors."""
    display_name = filename or "unknown"
    try:
        result = process_and_store_resume(
            store=store,
            filename=filename,
            content_type=content_type,
            content=content,
        )
        return BulkUploadItemResult(
            filename=result.original_filename,
            success=True,
            candidate_id=result.candidate_id,
            extraction_status=result.extraction_status,
            total_pages=result.total_pages,
        )
    except (
        FileValidationError,
        DuplicateResumeError,
        CorruptedPDFError,
        PasswordProtectedPDFError,
        EmptyPDFError,
        PDFExtractionError,
    ) as exc:
        return BulkUploadItemResult(
            filename=display_name,
            success=False,
            error=str(exc),
        )


def list_candidates(
    store: VectorStoreService, skip: int = 0, limit: int = 100
) -> CandidateListResponse:
    """Return total candidate count and a paginated list of candidates from ChromaDB."""
    total, resumes = store.list_resumes(skip=skip, limit=limit)
    return CandidateListResponse(
        total=total,
        candidates=[
            CandidateListItem(
                id=UUID(r.id),
                original_filename=r.original_filename,
                upload_timestamp=r.upload_timestamp,
                extraction_status=r.extraction_status,
                total_pages=r.total_pages,
            )
            for r in resumes
        ],
    )


def get_candidate_detail(store: VectorStoreService, candidate_id: UUID) -> CandidateDetailResponse:
    """Fetch a candidate along with its ordered pages from ChromaDB."""
    stored = store.get_resume(str(candidate_id), include_pages=True)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)

    return CandidateDetailResponse(
        id=UUID(stored.id),
        original_filename=stored.original_filename,
        file_hash=stored.file_hash,
        upload_timestamp=stored.upload_timestamp,
        extraction_status=stored.extraction_status,
        total_pages=stored.total_pages,
        extracted_text=stored.extracted_text,
        cleaned_text=stored.cleaned_text,
        pages=[
            ResumePageResponse(
                id=p.id,
                page_number=p.page_number,
                page_text=p.page_text,
            )
            for p in stored.pages
        ],
    )


def get_candidate_cleaned_text(
    store: VectorStoreService, candidate_id: UUID
) -> CandidateTextResponse:
    """Return cleaned full text and page-level text for a candidate."""
    stored = store.get_resume(str(candidate_id), include_pages=True)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)

    pages = [
        CandidateTextPage(
            page_number=page.page_number,
            page_text=page.page_text,
            cleaned_page_text=clean_resume_text(page.page_text),
        )
        for page in stored.pages
    ]
    return CandidateTextResponse(
        candidate_id=UUID(stored.id),
        original_filename=stored.original_filename,
        extraction_status=stored.extraction_status,
        total_pages=stored.total_pages,
        cleaned_text=stored.cleaned_text,
        pages=pages,
    )


def delete_candidate(store: VectorStoreService, candidate_id: UUID) -> None:
    """Delete a candidate's resume, pages, and all vector chunks from ChromaDB."""
    from app.services.search_service import refresh_bm25_index_if_active

    stored = store.get_resume(str(candidate_id), include_pages=False)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)
    store.delete_candidate_data(str(candidate_id))
    refresh_bm25_index_if_active(store)


# ------------------------------------------------------------------
# Stage 2 Operations: Section Detection, Semantic Chunking & Embeddings
# ------------------------------------------------------------------


def _detect_sections_for_stored(stored: StoredResume) -> list[DetectedSection]:
    """Run deterministic section detection on a stored resume."""
    pages = [(p.page_number, p.page_text) for p in stored.pages]
    return detect_sections(pages=pages, fallback_text=stored.cleaned_text)


def get_candidate_sections(
    store: VectorStoreService, candidate_id: UUID
) -> CandidateSectionsResponse:
    """Detect and return sections for an uploaded candidate resume."""
    stored = store.get_resume(str(candidate_id), include_pages=True)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)

    sections = _detect_sections_for_stored(stored)
    return CandidateSectionsResponse(
        candidate_id=UUID(stored.id),
        original_filename=stored.original_filename,
        total_sections=len(sections),
        sections=[
            DetectedSectionResponse(
                section_name=sec.section_name,
                section_order=sec.section_order,
                page_start=sec.page_start,
                page_end=sec.page_end,
                word_count=sec.word_count,
                content=sec.content,
            )
            for sec in sections
        ],
    )


def process_candidate_resume(
    store: VectorStoreService,
    embedder: EmbeddingService,
    candidate_id: UUID,
) -> ProcessResumeResponse:
    """Detect sections, perform semantic chunking, embed locally, and store in ChromaDB."""
    stored = store.get_resume(str(candidate_id), include_pages=True)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)

    if stored.extraction_status != ExtractionStatus.COMPLETED.value or not stored.cleaned_text.strip():
        raise ResumeNotProcessableError(
            f"Candidate '{candidate_id}' has status '{stored.extraction_status}' "
            "and no extractable text to process."
        )

    sections = _detect_sections_for_stored(stored)
    if not sections:
        raise ResumeNotProcessableError(
            f"No processable sections could be extracted for candidate '{candidate_id}'."
        )

    chunks = chunk_sections(
        sections=sections,
        embed_fn=embedder.embed_texts if settings.semantic_chunking_enabled else None,
    )

    chunk_texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(chunk_texts)

    chunk_payloads = [
        {
            "original_filename": stored.original_filename,
            "section_name": c.section_name,
            "section_order": c.section_order,
            "chunk_order": c.chunk_order,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "word_count": c.word_count,
            "text": c.text,
        }
        for c in chunks
    ]

    from app.services.search_service import refresh_bm25_index_if_active

    store.replace_candidate_chunks(
        candidate_id=stored.id,
        chunks=chunk_payloads,
        embeddings=embeddings,
    )
    refresh_bm25_index_if_active(store)

    return ProcessResumeResponse(
        candidate_id=UUID(stored.id),
        original_filename=stored.original_filename,
        total_sections=len(sections),
        total_chunks=len(chunks),
        embedding_dimension=embedder.get_dimension(),
        collection_name=settings.chroma_chunks_collection,
        section_names=[s.section_name for s in sections],
        message="Resume processed, semantically chunked, embedded, and stored in ChromaDB.",
    )


def process_all_resumes(
    store: VectorStoreService,
    embedder: EmbeddingService,
) -> BulkProcessResponse:
    """Process all eligible resumes in ChromaDB, reporting per-candidate failures."""
    _, all_resumes = store.list_resumes(skip=0, limit=10000)
    results: list[BulkProcessItemResult] = []

    for resume in all_resumes:
        cid = UUID(resume.id)
        try:
            proc = process_candidate_resume(store=store, embedder=embedder, candidate_id=cid)
            results.append(
                BulkProcessItemResult(
                    candidate_id=cid,
                    original_filename=resume.original_filename,
                    success=True,
                    total_sections=proc.total_sections,
                    total_chunks=proc.total_chunks,
                )
            )
        except Exception as exc:
            results.append(
                BulkProcessItemResult(
                    candidate_id=cid,
                    original_filename=resume.original_filename,
                    success=False,
                    error=str(exc),
                )
            )

    succeeded = sum(1 for r in results if r.success)
    return BulkProcessResponse(
        total_resumes=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        results=results,
    )


def get_candidate_chunks(
    store: VectorStoreService,
    candidate_id: UUID,
) -> CandidateChunksResponse:
    """Retrieve all chunks for a candidate from ChromaDB using metadata filtering."""
    stored = store.get_resume(str(candidate_id), include_pages=False)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)

    chunks = store.get_candidate_chunks(str(candidate_id), include_embeddings=True)
    return CandidateChunksResponse(
        candidate_id=candidate_id,
        total_chunks=len(chunks),
        chunks=[
            ChunkResponse(
                chunk_id=c.chunk_id,
                text=c.text,
                metadata=ChunkMetadataResponse(**c.metadata),
                embedding_dimension=len(c.embedding) if c.embedding is not None else None,
            )
            for c in chunks
        ],
    )


def get_candidate_chunk_by_id(
    store: VectorStoreService,
    candidate_id: UUID,
    chunk_id: str,
) -> ChunkResponse:
    """Retrieve a specific chunk for a candidate from ChromaDB."""
    stored = store.get_resume(str(candidate_id), include_pages=False)
    if stored is None:
        raise CandidateNotFoundError(candidate_id)

    chunk = store.get_chunk_by_id(str(candidate_id), chunk_id, include_embedding=True)
    if chunk is None:
        raise ChunkNotFoundError(candidate_id, chunk_id)

    return ChunkResponse(
        chunk_id=chunk.chunk_id,
        text=chunk.text,
        metadata=ChunkMetadataResponse(**chunk.metadata),
        embedding_dimension=len(chunk.embedding) if chunk.embedding is not None else None,
    )
