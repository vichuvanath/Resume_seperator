"""Section-based semantic resume chunker."""

from dataclasses import dataclass
from typing import Callable, Optional

from app.config import settings
from app.services.section_detector import DetectedSection, SectionLine
from app.utils.text_splitter import (
    TextUnit,
    cosine_similarity,
    count_words,
    split_oversized_unit_by_words,
    split_sentences,
    take_trailing_words,
)

EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class ResumeChunk:
    """A semantically coherent, section-scoped chunk ready for embedding and storage."""

    section_name: str
    section_order: int
    chunk_order: int
    page_start: int
    page_end: int
    word_count: int
    text: str


def _lines_to_paragraph_units(lines: list[SectionLine]) -> list[TextUnit]:
    """Group SectionLines into paragraph TextUnits separated by blank lines."""
    if not lines:
        return []

    paragraphs: list[TextUnit] = []
    buf_texts: list[str] = []
    buf_pages: list[int] = []

    def _flush() -> None:
        if not buf_texts:
            return
        text = "\n".join(buf_texts).strip()
        if text:
            paragraphs.append(
                TextUnit(
                    text=text,
                    page_start=min(buf_pages),
                    page_end=max(buf_pages),
                    word_count=count_words(text),
                )
            )
        buf_texts.clear()
        buf_pages.clear()

    for line in lines:
        if not line.text.strip():
            _flush()
        else:
            buf_texts.append(line.text.strip())
            buf_pages.append(line.page_number)
    _flush()

    return paragraphs


def _prepare_units_for_section(
    section: DetectedSection,
    max_chunk_words: int,
) -> list[TextUnit]:
    """Build paragraph-first units, splitting oversized paragraphs at sentence boundaries."""
    if section.lines:
        raw_paragraphs = _lines_to_paragraph_units(section.lines)
    else:
        raw_paragraphs = [
            TextUnit(
                text=p.strip(),
                page_start=section.page_start,
                page_end=section.page_end,
                word_count=count_words(p.strip()),
            )
            for p in section.content.split("\n\n")
            if p.strip()
        ]

    units: list[TextUnit] = []
    for para in raw_paragraphs:
        if para.word_count <= max_chunk_words:
            units.append(para)
        else:
            sentences = split_sentences(para.text)
            for sent in sentences:
                sent_unit = TextUnit(
                    text=sent,
                    page_start=para.page_start,
                    page_end=para.page_end,
                    word_count=count_words(sent),
                )
                if sent_unit.word_count <= max_chunk_words:
                    units.append(sent_unit)
                else:
                    units.extend(split_oversized_unit_by_words(sent_unit, max_chunk_words))
    return units


def chunk_sections(
    sections: list[DetectedSection],
    max_chunk_words: Optional[int] = None,
    min_chunk_words: Optional[int] = None,
    overlap_words: Optional[int] = None,
    semantic_enabled: Optional[bool] = None,
    similarity_threshold: Optional[float] = None,
    embed_fn: Optional[EmbedFn] = None,
) -> list[ResumeChunk]:
    """Chunk detected sections using paragraph/sentence boundaries and semantic similarity.

    Never combines unrelated sections, preserves short sections, and maintains
    page references and configurable word overlap across multi-chunk sections.
    """
    max_words = max_chunk_words if max_chunk_words is not None else settings.max_chunk_words
    min_words = min_chunk_words if min_chunk_words is not None else settings.min_chunk_words
    overlap = overlap_words if overlap_words is not None else settings.chunk_overlap_words
    use_semantic = (
        semantic_enabled if semantic_enabled is not None else settings.semantic_chunking_enabled
    )
    threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.semantic_similarity_threshold
    )

    all_chunks: list[ResumeChunk] = []
    global_chunk_order = 1

    for section in sections:
        units = _prepare_units_for_section(section, max_words)
        if not units:
            continue

        # Short section preservation: if the whole section fits comfortably under max_words
        # and is below min_words (or single unit), keep it as one chunk.
        total_section_words = sum(u.word_count for u in units)
        if len(units) == 1 or total_section_words <= min_words:
            combined_text = "\n\n".join(u.text for u in units).strip()
            all_chunks.append(
                ResumeChunk(
                    section_name=section.section_name,
                    section_order=section.section_order,
                    chunk_order=global_chunk_order,
                    page_start=min(u.page_start for u in units),
                    page_end=max(u.page_end for u in units),
                    word_count=count_words(combined_text),
                    text=combined_text,
                )
            )
            global_chunk_order += 1
            continue

        # Compute semantic similarities between adjacent units when enabled
        adjacent_similarities: list[float] = []
        if use_semantic and embed_fn is not None and len(units) > 1:
            unit_embeddings = embed_fn([u.text for u in units])
            for idx in range(len(units) - 1):
                sim = cosine_similarity(unit_embeddings[idx], unit_embeddings[idx + 1])
                adjacent_similarities.append(sim)

        # Group units into chunks
        grouped_units: list[list[TextUnit]] = []
        current_group: list[TextUnit] = [units[0]]
        current_words = units[0].word_count

        for idx in range(1, len(units)):
            next_unit = units[idx]
            exceeds_max = (current_words + next_unit.word_count) > max_words

            semantic_break = False
            if adjacent_similarities and current_words >= min_words:
                if adjacent_similarities[idx - 1] < threshold:
                    semantic_break = True

            if exceeds_max or semantic_break:
                grouped_units.append(current_group)
                current_group = [next_unit]
                current_words = next_unit.word_count
            else:
                current_group.append(next_unit)
                current_words += next_unit.word_count

        if current_group:
            grouped_units.append(current_group)

        # Emit ResumeChunk objects with configurable word overlap between chunks in the same section
        prev_chunk_text = ""
        for group_idx, group in enumerate(grouped_units):
            body_text = "\n\n".join(u.text for u in group).strip()
            if group_idx > 0 and overlap > 0 and prev_chunk_text:
                available_for_overlap = max(0, max_words - count_words(body_text))
                effective_overlap = min(overlap, available_for_overlap)
                overlap_prefix = take_trailing_words(prev_chunk_text, effective_overlap)
                chunk_text = f"{overlap_prefix}\n\n{body_text}".strip() if overlap_prefix else body_text
            else:
                chunk_text = body_text

            all_chunks.append(
                ResumeChunk(
                    section_name=section.section_name,
                    section_order=section.section_order,
                    chunk_order=global_chunk_order,
                    page_start=min(u.page_start for u in group),
                    page_end=max(u.page_end for u in group),
                    word_count=count_words(chunk_text),
                    text=chunk_text,
                )
            )
            prev_chunk_text = body_text
            global_chunk_order += 1

    return all_chunks
