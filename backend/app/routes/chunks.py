"""API routes for Stage 2 section detection, chunking, and ChromaDB retrieval."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas import (
    CandidateChunksResponse,
    CandidateSectionsResponse,
    ChunkResponse,
    ProcessResumeResponse,
)
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.resume_service import (
    CandidateNotFoundError,
    ChunkNotFoundError,
    ResumeNotProcessableError,
    get_candidate_chunk_by_id,
    get_candidate_chunks,
    get_candidate_sections,
    process_candidate_resume,
)
from app.services.vector_store import VectorStoreService, get_vector_store

router = APIRouter(prefix="/resumes", tags=["Sections & Chunks"])


@router.post(
    "/{candidate_id}/process",
    response_model=ProcessResumeResponse,
    status_code=status.HTTP_200_OK,
    summary="Detect sections, semantically chunk, embed, and store in ChromaDB",
)
def process_resume(
    candidate_id: UUID,
    store: VectorStoreService = Depends(get_vector_store),
    embedder: EmbeddingService = Depends(get_embedding_service),
) -> ProcessResumeResponse:
    """Process a candidate's extracted text into section-based semantic chunks and store vectors."""
    try:
        return process_candidate_resume(
            store=store,
            embedder=embedder,
            candidate_id=candidate_id,
        )
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ResumeNotProcessableError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


@router.get(
    "/{candidate_id}/sections",
    response_model=CandidateSectionsResponse,
    summary="Get detected resume sections",
)
def get_sections(
    candidate_id: UUID,
    store: VectorStoreService = Depends(get_vector_store),
) -> CandidateSectionsResponse:
    """Return detected section names and their extracted content."""
    try:
        return get_candidate_sections(store=store, candidate_id=candidate_id)
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{candidate_id}/chunks",
    response_model=CandidateChunksResponse,
    summary="Get all chunks for a candidate from ChromaDB",
)
def get_chunks(
    candidate_id: UUID,
    store: VectorStoreService = Depends(get_vector_store),
) -> CandidateChunksResponse:
    """Retrieve all chunks belonging to a candidate using ChromaDB metadata filtering."""
    try:
        return get_candidate_chunks(store=store, candidate_id=candidate_id)
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{candidate_id}/chunks/{chunk_id}",
    response_model=ChunkResponse,
    summary="Get a specific chunk by ID",
)
def get_chunk(
    candidate_id: UUID,
    chunk_id: str,
    store: VectorStoreService = Depends(get_vector_store),
) -> ChunkResponse:
    """Retrieve a specific chunk belonging to a candidate."""
    try:
        return get_candidate_chunk_by_id(
            store=store,
            candidate_id=candidate_id,
            chunk_id=chunk_id,
        )
    except (CandidateNotFoundError, ChunkNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
