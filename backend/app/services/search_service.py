"""Orchestration service for Stage 3 search, BM25 index lifecycle, and health reporting."""

from typing import Optional
from uuid import UUID

from app.config import settings
from app.schemas import (
    ChunkMetadataResponse,
    ChunkResponse,
    RebuildIndexResponse,
    SearchCandidateDetailResponse,
    SearchHealthResponse,
    SearchRequest,
    SearchResponse,
)
from app.services.bm25_search import BM25SearchService
from app.services.candidate_ranker import rank_candidates
from app.services.embedding_service import EmbeddingService
from app.services.hybrid_search import hybrid_search_chunks
from app.services.resume_service import CandidateNotFoundError
from app.services.skill_matcher import SkillMatcher
from app.services.vector_search import search_chunks_by_vector
from app.services.vector_store import VectorStoreService
from app.utils.skill_dictionary import resolve_section_filters


class SearchService:
    """Coordinates vector search, BM25 keyword search, hybrid RRF, and candidate ranking."""

    def __init__(
        self,
        store: VectorStoreService,
        embedder: EmbeddingService,
        bm25_service: Optional[BM25SearchService] = None,
        skill_matcher: Optional[SkillMatcher] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25_service or BM25SearchService(store=store)
        self.skill_matcher = skill_matcher or SkillMatcher()

    def _resolve_filters(
        self, request: SearchRequest
    ) -> tuple[Optional[set[str]], Optional[list[str]]]:
        if not request.filters:
            return None, None
        sections = resolve_section_filters(request.filters.sections)
        candidate_ids = request.filters.candidate_ids or None
        return sections, candidate_ids

    def search_hybrid(self, request: SearchRequest) -> SearchResponse:
        """Execute hybrid retrieval (Vector + BM25 via RRF) and candidate-level ranking."""
        sections, candidate_ids = self._resolve_filters(request)
        chunks = hybrid_search_chunks(
            query=request.query,
            store=self.store,
            embedder=self.embedder,
            bm25_service=self.bm25,
            sections=sections,
            candidate_ids=candidate_ids,
        )
        total, results = rank_candidates(
            query=request.query,
            retrieved_chunks=chunks,
            retrieval_mode="hybrid",
            top_k=request.top_k,
            offset=request.offset,
            skill_matcher=self.skill_matcher,
        )
        return SearchResponse(
            query=request.query,
            retrieval_mode="hybrid",
            total_candidates=total,
            results=results,
        )

    def search_vector(self, request: SearchRequest) -> SearchResponse:
        """Execute ChromaDB vector similarity search only and rank candidates."""
        sections, candidate_ids = self._resolve_filters(request)
        chunks = search_chunks_by_vector(
            query=request.query,
            store=self.store,
            embedder=self.embedder,
            sections=sections,
            candidate_ids=candidate_ids,
        )
        total, results = rank_candidates(
            query=request.query,
            retrieved_chunks=chunks,
            retrieval_mode="vector",
            top_k=request.top_k,
            offset=request.offset,
            skill_matcher=self.skill_matcher,
        )
        return SearchResponse(
            query=request.query,
            retrieval_mode="vector",
            total_candidates=total,
            results=results,
        )

    def search_keyword(self, request: SearchRequest) -> SearchResponse:
        """Execute BM25 keyword search only and rank candidates."""
        sections, candidate_ids = self._resolve_filters(request)
        chunks = self.bm25.search(
            query=request.query,
            sections=sections,
            candidate_ids=candidate_ids,
        )
        total, results = rank_candidates(
            query=request.query,
            retrieved_chunks=chunks,
            retrieval_mode="keyword",
            top_k=request.top_k,
            offset=request.offset,
            skill_matcher=self.skill_matcher,
        )
        return SearchResponse(
            query=request.query,
            retrieval_mode="keyword",
            total_candidates=total,
            results=results,
        )

    def get_candidate_with_chunks(self, candidate_id: UUID) -> SearchCandidateDetailResponse:
        """Retrieve candidate metadata and all associated chunks from ChromaDB."""
        cid = str(candidate_id)
        stored = self.store.get_resume(cid, include_pages=False)
        if stored is None:
            raise CandidateNotFoundError(candidate_id)

        chunks = self.store.get_candidate_chunks(cid, include_embeddings=True)
        return SearchCandidateDetailResponse(
            candidate_id=stored.id,
            original_filename=stored.original_filename,
            extraction_status=stored.extraction_status,
            total_pages=stored.total_pages,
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

    def rebuild_bm25_index(self) -> RebuildIndexResponse:
        """Rebuild the in-memory BM25 index from ChromaDB records."""
        indexed_chunks, indexed_candidates = self.bm25.rebuild_index()
        return RebuildIndexResponse(
            indexed_chunks=indexed_chunks,
            indexed_candidates=indexed_candidates,
            message="In-memory BM25 index rebuilt successfully from ChromaDB.",
        )

    def get_health(self) -> SearchHealthResponse:
        """Report ChromaDB, embedding model, and BM25 index status."""
        try:
            resumes_count, chunks_count = self.store.get_collection_counts()
            chromadb_status = "connected"
        except Exception as exc:
            resumes_count, chunks_count = 0, 0
            chromadb_status = f"error: {exc}"

        try:
            dim = self.embedder.get_dimension()
            embedding_status = f"ready (dim={dim})"
        except Exception as exc:
            embedding_status = f"error: {exc}"

        self.bm25.ensure_built()
        bm25_status = (
            f"ready ({self.bm25.indexed_chunk_count} chunks)"
            if self.bm25.is_built
            else "not_built"
        )

        return SearchHealthResponse(
            chromadb_status=chromadb_status,
            embedding_model_status=embedding_status,
            embedding_model_name=settings.embedding_model_name,
            indexed_candidates=max(resumes_count, self.bm25.indexed_candidate_count),
            stored_chunks=chunks_count,
            bm25_index_status=bm25_status,
        )


_bm25_service: Optional[BM25SearchService] = None


def get_bm25_service(store: VectorStoreService) -> BM25SearchService:
    """Return the singleton BM25SearchService bound to the given store."""
    global _bm25_service
    if _bm25_service is None or _bm25_service._store is not store:
        _bm25_service = BM25SearchService(store=store)
    return _bm25_service


def refresh_bm25_index_if_active(store: VectorStoreService) -> None:
    """Refresh the cached BM25 index when chunks in ChromaDB are modified."""
    global _bm25_service
    if _bm25_service is not None and _bm25_service._store is store:
        _bm25_service.rebuild_index()


def reset_bm25_service() -> None:
    """Reset the cached BM25SearchService singleton (useful for tests)."""
    global _bm25_service
    _bm25_service = None
