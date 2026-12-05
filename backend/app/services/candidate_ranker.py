"""Candidate-level grouping, multi-signal ranking, and deterministic explanations."""

from collections import defaultdict
from typing import Optional

from app.config import settings
from app.schemas import CandidateSearchResult, MatchingChunkResult
from app.services.skill_matcher import SkillMatcher
from app.services.vector_search import RetrievedChunk

_EXPERIENCE_SECTIONS = frozenset(
    {
        "Work Experience",
        "Professional Experience",
        "Internships",
        "Projects",
    }
)


def _normalize_chunk_score(score: float, retrieval_mode: str, rrf_k: int) -> float:
    """Normalize top chunk score into [0, 1] depending on retrieval mode."""
    if retrieval_mode == "hybrid":
        # Maximum theoretical RRF score when ranked #1 in both vector and BM25
        max_rrf = 2.0 / (rrf_k + 1)
        return min(1.0, score / max_rrf) if max_rrf > 0 else 0.0
    if retrieval_mode == "vector":
        return max(0.0, min(1.0, score))
    # BM25 scores are unbounded positive floats; saturate smoothly
    return score / (score + 1.0) if score > 0 else 0.0


def _build_explanation(
    matched_skills: list[str],
    missing_skills: list[str],
    matching_sections: list[str],
    chunk_count: int,
) -> str:
    """Build a deterministic explanation from actual matched evidence (no LLM)."""
    parts: list[str] = []
    if matched_skills:
        parts.append(f"Matched skills: {', '.join(matched_skills)}")
    if missing_skills:
        parts.append(f"Missing requested skills: {', '.join(missing_skills)}")
    if matching_sections:
        parts.append(f"Matched in sections: {', '.join(matching_sections)}")
    parts.append(f"Supported by {chunk_count} retrieved chunk(s)")
    return ". ".join(parts) + "."


def rank_candidates(
    query: str,
    retrieved_chunks: list[RetrievedChunk],
    retrieval_mode: str = "hybrid",
    top_k: Optional[int] = None,
    offset: int = 0,
    skill_matcher: Optional[SkillMatcher] = None,
) -> tuple[int, list[CandidateSearchResult]]:
    """Group retrieved chunks by candidate_id and compute candidate-level relevance rankings.

    Prevents score inflation from overlapping chunks by capping the additional-chunk bonus
    and counting distinct matching sections rather than raw chunk repetitions.
    """
    if not retrieved_chunks:
        return 0, []

    matcher = skill_matcher or SkillMatcher()
    limit = top_k if top_k is not None else settings.default_top_k
    rrf_k = settings.rrf_k
    cap_bonus = max(1, settings.max_additional_chunks_for_bonus)

    grouped: dict[str, list[RetrievedChunk]] = defaultdict(list)
    for chunk in retrieved_chunks:
        grouped[chunk.candidate_id].append(chunk)

    scored_candidates: list[tuple[float, CandidateSearchResult]] = []

    for cid, chunks in grouped.items():
        chunks.sort(key=lambda c: c.score, reverse=True)
        top_chunk = chunks[0]
        top_score_norm = _normalize_chunk_score(top_chunk.score, retrieval_mode, rrf_k)

        # Preserve section order of appearance, deduplicated
        matching_sections = list(dict.fromkeys(c.section_name for c in chunks if c.section_name))

        # Cap additional evidence bonus by distinct sections/chunks to avoid overlap inflation
        extra_evidence = max(0, min(len(matching_sections) - 1, cap_bonus))
        additional_bonus = extra_evidence / cap_bonus

        combined_text = "\n".join(c.text for c in chunks)
        skill_result = matcher.match_query_to_text(query=query, candidate_text=combined_text)

        has_experience_match = any(sec in _EXPERIENCE_SECTIONS for sec in matching_sections)
        experience_bonus = 1.0 if has_experience_match else 0.0

        # If query has no dictionary skills, redistribute skill weight to top chunk score
        if skill_result.requested_skills:
            relevance = (
                settings.rank_weight_top_rrf * top_score_norm
                + settings.rank_weight_additional_chunks * additional_bonus
                + settings.rank_weight_skill_match * skill_result.match_score
                + settings.rank_weight_experience_section * experience_bonus
            )
        else:
            total_non_skill = (
                settings.rank_weight_top_rrf
                + settings.rank_weight_additional_chunks
                + settings.rank_weight_experience_section
            )
            scale = 1.0 / total_non_skill if total_non_skill > 0 else 1.0
            relevance = scale * (
                settings.rank_weight_top_rrf * top_score_norm
                + settings.rank_weight_additional_chunks * additional_bonus
                + settings.rank_weight_experience_section * experience_bonus
            )

        relevance = round(min(1.0, max(0.0, relevance)), 4)

        explanation = _build_explanation(
            matched_skills=skill_result.matched_skills,
            missing_skills=skill_result.missing_skills,
            matching_sections=matching_sections,
            chunk_count=len(chunks),
        )

        matching_chunk_models = [
            MatchingChunkResult(
                chunk_id=c.chunk_id,
                section=c.section_name,
                text=c.text,
                retrieval_score=round(c.score, 4),
                page_start=c.page_start,
                page_end=c.page_end,
            )
            for c in chunks
        ]

        scored_candidates.append(
            (
                relevance,
                CandidateSearchResult(
                    candidate_id=cid,
                    original_filename=top_chunk.original_filename,
                    rank=0,
                    relevance_score=relevance,
                    matched_skills=skill_result.matched_skills,
                    missing_skills=skill_result.missing_skills,
                    matching_sections=matching_sections,
                    explanation=explanation,
                    matching_chunks=matching_chunk_models,
                ),
            )
        )

    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    total_candidates = len(scored_candidates)
    paginated = scored_candidates[offset : offset + limit]

    ranked_results: list[CandidateSearchResult] = []
    for idx, (_score, candidate) in enumerate(paginated, start=offset + 1):
        ranked_results.append(candidate.model_copy(update={"rank": idx}))

    return total_candidates, ranked_results
