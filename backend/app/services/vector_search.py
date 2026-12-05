"""Vector similarity search over ChromaDB resume_chunks."""

from dataclasses import dataclass
from typing import Any, Optional

from app.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk retrieved by vector search, BM25, or hybrid RRF."""

    chunk_id: str
    candidate_id: str
    original_filename: str
    section_name: str
    text: str
    page_start: int
    page_end: int
    score: float
    rank: int


def build_chroma_where_filter(
    sections: Optional[set[str]] = None,
    candidate_ids: Optional[list[str]] = None,
) -> Optional[dict[str, Any]]:
    """Construct a ChromaDB metadata ``where`` filter for sections and/or candidate IDs."""
    clauses: list[dict[str, Any]] = []
    if sections:
        clauses.append({"section_name": {"$in": sorted(sections)}})
    if candidate_ids:
        clauses.append({"candidate_id": {"$in": list(candidate_ids)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def search_chunks_by_vector(
    query: str,
    store: VectorStoreService,
    embedder: EmbeddingService,
    limit: Optional[int] = None,
    sections: Optional[set[str]] = None,
    candidate_ids: Optional[list[str]] = None,
) -> list[RetrievedChunk]:
    """Embed ``query`` locally and retrieve top matching chunks from ChromaDB."""
    top_n = limit if limit is not None else settings.vector_retrieval_limit
    if not query.strip() or top_n <= 0:
        return []

    query_embedding = embedder.embed_texts([query.strip()])[0]
    where_filter = build_chroma_where_filter(sections=sections, candidate_ids=candidate_ids)
    raw_results = store.query_chunks(
        query_embedding=query_embedding,
        n_results=top_n,
        where=where_filter,
    )

    retrieved: list[RetrievedChunk] = []
    for idx, (chunk, distance) in enumerate(raw_results, start=1):
        meta = chunk.metadata
        similarity = max(0.0, 1.0 - distance)
        retrieved.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                candidate_id=str(meta.get("candidate_id", "")),
                original_filename=str(meta.get("original_filename", "")),
                section_name=str(meta.get("section_name", "")),
                text=chunk.text,
                page_start=int(meta.get("page_start", 1)),
                page_end=int(meta.get("page_end", 1)),
                score=round(similarity, 6),
                rank=idx,
            )
        )

    return retrieved
