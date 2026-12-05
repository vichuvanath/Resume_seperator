"""Pydantic schemas for Stage 1 & Stage 2 API requests and responses."""

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class ExtractionStatus(str, Enum):
    """Possible extraction statuses for an uploaded resume."""

    COMPLETED = "completed"
    OCR_REQUIRED = "ocr_required"
    FAILED = "failed"


class ResumePageResponse(BaseModel):
    """Page-level extracted text representation."""

    id: str
    page_number: int
    page_text: str


class ResumeUploadResponse(BaseModel):
    """Response returned after uploading a single PDF (may contain 1 or multiple resumes)."""

    candidate_id: UUID
    candidate_ids: list[UUID] = []
    total_resumes_detected: int = 1
    original_filename: str
    file_hash: str
    extraction_status: str
    total_pages: int
    message: str


class BulkUploadItemResult(BaseModel):
    """Individual result for a file in a bulk upload request."""

    filename: str
    success: bool
    candidate_id: Optional[UUID] = None
    extraction_status: Optional[str] = None
    total_pages: Optional[int] = None
    error: Optional[str] = None


class BulkUploadResponse(BaseModel):
    """Aggregated response for a bulk resume upload request."""

    total_files: int
    succeeded: int
    failed: int
    results: list[BulkUploadItemResult]


class CandidateListItem(BaseModel):
    """Summary view of an uploaded candidate."""

    id: UUID
    original_filename: str
    upload_timestamp: datetime
    extraction_status: str
    total_pages: int


class CandidateListResponse(BaseModel):
    """List of uploaded candidates."""

    total: int
    candidates: list[CandidateListItem]


class CandidateDetailResponse(BaseModel):
    """Detailed view of a candidate including raw, cleaned, and page-level text."""

    id: UUID
    original_filename: str
    file_hash: str
    upload_timestamp: datetime
    extraction_status: str
    total_pages: int
    extracted_text: str
    cleaned_text: str
    pages: list[ResumePageResponse]


class CandidateTextPage(BaseModel):
    """Cleaned and raw page text for the text endpoint."""

    page_number: int
    page_text: str
    cleaned_page_text: str


class CandidateTextResponse(BaseModel):
    """Cleaned text response with page breakdown."""

    candidate_id: UUID
    original_filename: str
    extraction_status: str
    total_pages: int
    cleaned_text: str
    pages: list[CandidateTextPage]


class DeleteResumeResponse(BaseModel):
    """Confirmation returned when a candidate and all vector records are deleted."""

    candidate_id: UUID
    message: str


# ------------------------------------------------------------------
# Stage 2 Schemas: Sections, Chunks, Embeddings & Processing
# ------------------------------------------------------------------


class DetectedSectionResponse(BaseModel):
    """A detected resume section and its extracted content."""

    section_name: str
    section_order: int
    page_start: int
    page_end: int
    word_count: int
    content: str


class CandidateSectionsResponse(BaseModel):
    """Detected sections for a candidate resume."""

    candidate_id: UUID
    original_filename: str
    total_sections: int
    sections: list[DetectedSectionResponse]


class ChunkMetadataResponse(BaseModel):
    """Metadata stored alongside a chunk in ChromaDB."""

    candidate_id: str
    original_filename: str
    section_name: str
    section_order: int
    chunk_order: int
    page_start: int
    page_end: int
    word_count: int
    processing_timestamp: str


class ChunkResponse(BaseModel):
    """A stored resume chunk retrieved from ChromaDB."""

    chunk_id: str
    text: str
    metadata: ChunkMetadataResponse
    embedding_dimension: Optional[int] = None


class CandidateChunksResponse(BaseModel):
    """List of chunks belonging to a candidate."""

    candidate_id: UUID
    total_chunks: int
    chunks: list[ChunkResponse]


class ProcessResumeResponse(BaseModel):
    """Processing statistics returned after section detection, chunking, and embedding."""

    candidate_id: UUID
    original_filename: str
    total_sections: int
    total_chunks: int
    embedding_dimension: int
    collection_name: str
    section_names: list[str]
    message: str


class BulkProcessItemResult(BaseModel):
    """Individual result for a candidate in process-all."""

    candidate_id: UUID
    original_filename: str
    success: bool
    total_sections: Optional[int] = None
    total_chunks: Optional[int] = None
    error: Optional[str] = None


class BulkProcessResponse(BaseModel):
    """Aggregated response for POST /resumes/process-all."""

    total_resumes: int
    succeeded: int
    failed: int
    results: list[BulkProcessItemResult]


# ------------------------------------------------------------------
# Stage 3 Schemas: Search, Hybrid Retrieval & Candidate Ranking
# ------------------------------------------------------------------


class SearchFilters(BaseModel):
    """Optional filters for narrowing resume search."""

    sections: Optional[list[str]] = None
    candidate_ids: Optional[list[str]] = None


class SearchRequest(BaseModel):
    """Search query payload for vector, keyword, and hybrid search endpoints."""

    query: str = Field(..., min_length=1, description="Natural-language or keyword search query")
    top_k: int = Field(default=10, ge=1, le=100, description="Maximum candidates to return")
    offset: int = Field(default=0, ge=0, description="Pagination offset")
    filters: Optional[SearchFilters] = None

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Search query must not be empty or whitespace only.")
        return stripped


class MatchingChunkResult(BaseModel):
    """A matching resume chunk returned inside a candidate search result."""

    chunk_id: str
    section: str
    text: str
    retrieval_score: float
    page_start: Optional[int] = None
    page_end: Optional[int] = None


class CandidateSearchResult(BaseModel):
    """Ranked candidate profile with matched skills, sections, and evidence chunks."""

    candidate_id: str
    original_filename: str = ""
    rank: int
    relevance_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    matching_sections: list[str]
    explanation: str
    matching_chunks: list[MatchingChunkResult]


class SearchResponse(BaseModel):
    """Response returned by /search/resumes, /search/vector, and /search/keyword."""

    query: str
    retrieval_mode: str
    total_candidates: int
    results: list[CandidateSearchResult]


class RebuildIndexResponse(BaseModel):
    """Confirmation returned after rebuilding the in-memory BM25 index."""

    indexed_chunks: int
    indexed_candidates: int
    message: str


class SearchHealthResponse(BaseModel):
    """Health and index status for Stage 3 search."""

    chromadb_status: str
    embedding_model_status: str
    embedding_model_name: str
    indexed_candidates: int
    stored_chunks: int
    bm25_index_status: str


class SearchCandidateDetailResponse(BaseModel):
    """Candidate metadata and all associated chunks from ChromaDB."""

    candidate_id: str
    original_filename: str
    extraction_status: str
    total_pages: int
    total_chunks: int
    chunks: list[ChunkResponse]
