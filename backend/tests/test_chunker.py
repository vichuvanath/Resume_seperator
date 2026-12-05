"""Unit tests for semantic and section-based chunking."""

from app.services.chunker import chunk_sections
from app.services.section_detector import DetectedSection, SectionLine


def test_short_sections_preserved_and_never_combined():
    sections = [
        DetectedSection(
            section_name="Skills",
            section_order=1,
            page_start=1,
            page_end=1,
            word_count=5,
            content="Python, FastAPI, ChromaDB, Docker, Git",
            lines=[SectionLine(1, "Python, FastAPI, ChromaDB, Docker, Git")],
        ),
        DetectedSection(
            section_name="Education",
            section_order=2,
            page_start=1,
            page_end=1,
            word_count=6,
            content="B.S. Computer Science, MIT, 2020",
            lines=[SectionLine(1, "B.S. Computer Science, MIT, 2020")],
        ),
    ]
    chunks = chunk_sections(sections, max_chunk_words=500, min_chunk_words=50, overlap_words=50)
    assert len(chunks) == 2
    assert chunks[0].section_name == "Skills"
    assert chunks[1].section_name == "Education"


def test_oversized_section_splits_with_overlap_and_never_splits_words():
    para1 = " ".join(f"alpha{i}" for i in range(60))
    para2 = " ".join(f"beta{i}" for i in range(60))
    section = DetectedSection(
        section_name="Work Experience",
        section_order=1,
        page_start=1,
        page_end=2,
        word_count=120,
        content=f"{para1}\n\n{para2}",
        lines=[
            SectionLine(1, para1),
            SectionLine(1, ""),
            SectionLine(2, para2),
        ],
    )
    chunks = chunk_sections(
        [section],
        max_chunk_words=80,
        min_chunk_words=30,
        overlap_words=10,
        semantic_enabled=False,
    )
    assert len(chunks) == 2
    assert chunks[0].word_count <= 80
    assert chunks[1].word_count <= 80
    # Verify overlap words from para1 appear in chunk 2
    assert "alpha59" in chunks[1].text
    assert chunks[0].page_start == 1
    assert chunks[1].page_end == 2


def test_semantic_chunking_splits_on_topic_shift():
    para1 = " ".join(f"cloud{i}" for i in range(55))
    para2 = " ".join(f"database{i}" for i in range(55))
    section = DetectedSection(
        section_name="Projects",
        section_order=1,
        page_start=1,
        page_end=1,
        word_count=110,
        content=f"{para1}\n\n{para2}",
        lines=[
            SectionLine(1, para1),
            SectionLine(1, ""),
            SectionLine(1, para2),
        ],
    )

    # Orthogonal vectors simulate a clear semantic topic shift (similarity = 0.0)
    def mock_orthogonal_embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0], [0.0, 1.0]][: len(texts)]

    chunks = chunk_sections(
        [section],
        max_chunk_words=500,
        min_chunk_words=50,
        overlap_words=10,
        semantic_enabled=True,
        similarity_threshold=0.5,
        embed_fn=mock_orthogonal_embed,
    )
    assert len(chunks) == 2
    assert "cloud0" in chunks[0].text
    assert "database0" in chunks[1].text
