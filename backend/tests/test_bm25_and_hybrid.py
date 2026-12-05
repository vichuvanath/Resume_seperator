"""Unit tests for RRF fusion, BM25 ranking, and candidate-level ranking."""

from app.services.candidate_ranker import rank_candidates
from app.services.hybrid_search import fuse_with_rrf
from app.services.vector_search import RetrievedChunk


def _make_chunk(
    chunk_id: str,
    candidate_id: str,
    section: str,
    text: str,
    score: float,
    rank: int,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        candidate_id=candidate_id,
        original_filename=f"{candidate_id}.pdf",
        section_name=section,
        text=text,
        page_start=1,
        page_end=1,
        score=score,
        rank=rank,
    )


def test_rrf_calculation_and_duplicate_chunk_merging():
    list_a = [
        _make_chunk("c1", "candA", "Skills", "Python FastAPI", 0.9, 1),
        _make_chunk("c2", "candB", "Skills", "Java Spring Boot", 0.7, 2),
    ]
    list_b = [
        _make_chunk("c2", "candB", "Skills", "Java Spring Boot", 5.0, 1),
        _make_chunk("c1", "candA", "Skills", "Python FastAPI", 4.0, 2),
    ]
    fused = fuse_with_rrf([list_a, list_b], rrf_k=60)
    assert len(fused) == 2
    # Both chunks appeared at rank 1 and rank 2 -> identical RRF = 1/61 + 1/62
    expected = round((1.0 / 61.0) + (1.0 / 62.0), 6)
    assert fused[0].score == expected
    assert fused[1].score == expected


def test_candidate_ranking_groups_and_ranks_stronger_evidence_higher():
    chunks = [
        _make_chunk("a1", "candA", "Technical Skills", "Python, FastAPI, PostgreSQL", 0.032, 1),
        _make_chunk("a2", "candA", "Work Experience", "Developed APIs using FastAPI and Python.", 0.030, 2),
        _make_chunk("b1", "candB", "Technical Skills", "Java, Spring Boot, MySQL", 0.015, 3),
    ]
    total, ranked = rank_candidates(
        query="Python developer with FastAPI and PostgreSQL experience",
        retrieved_chunks=chunks,
        retrieval_mode="hybrid",
        top_k=10,
    )
    assert total == 2
    assert ranked[0].candidate_id == "candA"
    assert ranked[0].rank == 1
    assert ranked[1].candidate_id == "candB"
    assert ranked[1].rank == 2
    assert ranked[0].relevance_score > ranked[1].relevance_score
    assert set(ranked[0].matched_skills) == {"python", "fastapi", "postgresql"}
    assert ranked[1].matched_skills == []
