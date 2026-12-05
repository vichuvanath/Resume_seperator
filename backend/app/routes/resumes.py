"""API routes for Stage 1 resume ingestion and batch Stage 2 processing."""

from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.schemas import (
    BulkProcessResponse,
    BulkUploadResponse,
    CandidateDetailResponse,
    CandidateListResponse,
    CandidateTextResponse,
    DeleteResumeResponse,
    ResumeUploadResponse,
)
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.pdf_extractor import (
    CorruptedPDFError,
    EmptyPDFError,
    PDFExtractionError,
    PasswordProtectedPDFError,
)
from app.services.resume_service import (
    CandidateNotFoundError,
    DuplicateResumeError,
    delete_candidate,
    get_candidate_cleaned_text,
    get_candidate_detail,
    list_candidates,
    process_all_resumes,
    process_and_store_resume,
    process_bulk_upload_item,
)
from app.services.vector_store import VectorStoreService, get_vector_store
from app.utils.file_validation import FileValidationError

router = APIRouter(prefix="/resumes", tags=["Resumes"])


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a single PDF resume",
)
async def upload_resume(
    file: UploadFile = File(..., description="PDF resume file to upload"),
    store: VectorStoreService = Depends(get_vector_store),
) -> ResumeUploadResponse:
    """Upload a single PDF resume, extract its text page by page, and store in ChromaDB."""
    content = await file.read()
    try:
        return process_and_store_resume(
            store=store,
            filename=file.filename,
            content_type=file.content_type,
            content=content,
        )
    except FileValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except DuplicateResumeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except (PasswordProtectedPDFError, CorruptedPDFError, EmptyPDFError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected PDF extraction error: {exc}",
        ) from exc


@router.post(
    "/bulk-upload",
    response_model=BulkUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload multiple PDF resumes",
)
async def bulk_upload_resumes(
    files: list[UploadFile] = File(..., description="Multiple PDF resume files"),
    store: VectorStoreService = Depends(get_vector_store),
) -> BulkUploadResponse:
    """Upload multiple PDF resumes. Each file is processed independently."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files were provided for upload.",
        )

    results = []
    for upload in files:
        content = await upload.read()
        item_result = process_bulk_upload_item(
            store=store,
            filename=upload.filename,
            content_type=upload.content_type,
            content=content,
        )
        results.append(item_result)

    succeeded = sum(1 for item in results if item.success)
    return BulkUploadResponse(
        total_files=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        results=results,
    )


@router.post(
    "/process-all",
    response_model=BulkProcessResponse,
    status_code=status.HTTP_200_OK,
    summary="Process all eligible resumes into sections, chunks, and embeddings",
)
def process_all(
    store: VectorStoreService = Depends(get_vector_store),
    embedder: EmbeddingService = Depends(get_embedding_service),
) -> BulkProcessResponse:
    """Process all eligible resumes in ChromaDB, reporting per-candidate failures."""
    return process_all_resumes(store=store, embedder=embedder)


@router.get(
    "",
    response_model=CandidateListResponse,
    summary="List uploaded candidates",
)
def get_resumes(
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(100, ge=1, le=500, description="Maximum number of records to return"),
    store: VectorStoreService = Depends(get_vector_store),
) -> CandidateListResponse:
    """List uploaded candidates with metadata and extraction status."""
    return list_candidates(store=store, skip=skip, limit=limit)


@router.get(
    "/{candidate_id}",
    response_model=CandidateDetailResponse,
    summary="Get extracted resume details",
)
def get_resume_detail(
    candidate_id: UUID,
    store: VectorStoreService = Depends(get_vector_store),
) -> CandidateDetailResponse:
    """Return full extracted and cleaned resume information for a candidate."""
    try:
        return get_candidate_detail(store=store, candidate_id=candidate_id)
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{candidate_id}/text",
    response_model=CandidateTextResponse,
    summary="Get cleaned resume text with page breakdown",
)
def get_resume_text(
    candidate_id: UUID,
    store: VectorStoreService = Depends(get_vector_store),
) -> CandidateTextResponse:
    """Return cleaned text and page-level text for a candidate."""
    try:
        return get_candidate_cleaned_text(store=store, candidate_id=candidate_id)
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/{candidate_id}",
    response_model=DeleteResumeResponse,
    summary="Delete a candidate and all associated vector records",
)
def remove_resume(
    candidate_id: UUID,
    store: VectorStoreService = Depends(get_vector_store),
) -> DeleteResumeResponse:
    """Delete a candidate, its pages, and all ChromaDB vector chunks."""
    try:
        delete_candidate(store=store, candidate_id=candidate_id)
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteResumeResponse(
        candidate_id=candidate_id,
        message=f"Candidate '{candidate_id}' and all associated ChromaDB records deleted.",
    )
