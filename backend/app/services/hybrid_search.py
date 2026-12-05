"""Hybrid retrieval combining vector similarity and BM25 using Reciprocal Rank Fusion (RRF)."""

from typing import Optional

from app.config import settings
from app.services.bm25_search import BM25SearchService
from app.services.embedding_service import EmbeddingService
from app.services.vector_search import RetrievedChunk, search_chunks_by_vector
from app.services.vector_store import VectorStoreService


def fuse_with_rrf(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: Optional[int] = None,
) -> list[RetrievedChunk]:
    """Combine multiple ranked chunk lists using Reciprocal Rank Fusion (RRF).

    Formula: ``RRF_score(d) = sum(1 / (k + rank_i(d)))``
    """
    k = rrf_k if rrf_k is not None else settings.rrf_k
    rrf_scores: dict[str, float] = {}
    chunk_lookup: dict[str, RetrievedChunk] = {}

    for chunk_list in ranked_lists:
        for item in chunk_list:
            rrf_scores[item.chunk_id] = rrf_scores.get(item.chunk_id, 0.0) + (1.0 / (k + item.rank))
            if item.chunk_id not in chunk_lookup:
                chunk_lookup[item.chunk_id] = item

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused: list[RetrievedChunk] = []
    for idx, cid in enumerate(sorted_ids, start=1):
        base = chunk_lookup[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                candidate_id=base.candidate_id,
                original_filename=base.original_filename,
                section_name=base.section_name,
                text=base.text,
                page_start=base.page_start,
                page_end=base.page_end,
                score=round(rrf_scores[cid], 6),
                rank=idx,
            )
        )
    return fused


def hybrid_search_chunks(
    query: str,
    store: VectorStoreService,
    embedder: EmbeddingService,
    bm25_service: BM25SearchService,
    vector_limit: Optional[int] = None,
    bm25_limit: Optional[int] = None,
    rrf_k: Optional[int] = None,
    sections: Optional[set[str]] = None,
    candidate_ids: Optional[list[str]] = None,
) -> list[RetrievedChunk]:
    """Run vector search and BM25 independently and merge rankings with RRF."""
    vector_results = search_chunks_by_vector(
        query=query,
        store=store,
        embedder=embedder,
        limit=vector_limit,
        sections=sections,
        candidate_ids=candidate_ids,
    )
    bm25_results = bm25_service.search(
        query=query,
        limit=bm25_limit,
        sections=sections,
        candidate_ids=candidate_ids,
    )
    return fuse_with_rrf([vector_results, bm25_results], rrf_k=rrf_k)
