"""API routes for Stage 3 resume search, hybrid ranking, and index management."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas import (
    RebuildIndexResponse,
    SearchCandidateDetailResponse,
    SearchHealthResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.resume_service import CandidateNotFoundError
from app.services.search_service import SearchService, get_bm25_service
from app.services.vector_store import VectorStoreService, get_vector_store

router = APIRouter(prefix="/search", tags=["Search"])


def get_search_service(
    store: VectorStoreService = Depends(get_vector_store),
    embedder: EmbeddingService = Depends(get_embedding_service),
) -> SearchService:
    """FastAPI dependency returning a configured SearchService."""
    bm25 = get_bm25_service(store)
    return SearchService(store=store, embedder=embedder, bm25_service=bm25)


@router.post(
    "/resumes",
    response_model=SearchResponse,
    summary="Hybrid resume search (Vector + BM25 + RRF + Candidate Ranking)",
)
def search_resumes(
    request: SearchRequest,
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Search resumes using hybrid retrieval (ChromaDB vector + BM25 + RRF)."""
    return service.search_hybrid(request)


@router.post(
    "/vector",
    response_model=SearchResponse,
    summary="Vector similarity search only",
)
def search_vector(
    request: SearchRequest,
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Search resumes using ChromaDB vector similarity only."""
    return service.search_vector(request)


@router.post(
    "/keyword",
    response_model=SearchResponse,
    summary="BM25 keyword search only",
)
def search_keyword(
    request: SearchRequest,
    service: SearchService = Depends(get_search_service),
) -> SearchResponse:
    """Search resumes using local BM25 keyword retrieval only."""
    return service.search_keyword(request)


@router.get(
    "/candidates/{candidate_id}",
    response_model=SearchCandidateDetailResponse,
    summary="Get candidate metadata and all chunks",
)
def get_search_candidate(
    candidate_id: UUID,
    service: SearchService = Depends(get_search_service),
) -> SearchCandidateDetailResponse:
    """Retrieve candidate information and all associated resume chunks."""
    try:
        return service.get_candidate_with_chunks(candidate_id)
    except CandidateNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post(
    "/rebuild-index",
    response_model=RebuildIndexResponse,
    summary="Rebuild in-memory BM25 index from ChromaDB",
)
def rebuild_index(
    service: SearchService = Depends(get_search_service),
) -> RebuildIndexResponse:
    """Rebuild the in-memory BM25 index using records from ChromaDB."""
    return service.rebuild_bm25_index()


@router.get(
    "/health",
    response_model=SearchHealthResponse,
    summary="Search engine health and index status",
)
def search_health(
    service: SearchService = Depends(get_search_service),
) -> SearchHealthResponse:
    """Return ChromaDB, embedding model, candidate/chunk counts, and BM25 index status."""
    return service.get_health()
