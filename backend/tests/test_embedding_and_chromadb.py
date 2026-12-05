"""Tests for local offline embeddings and ChromaDB persistence across restarts."""

from pathlib import Path

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService


def test_offline_embedding_generation_and_empty_handling(shared_embedder: EmbeddingService):
    dim = shared_embedder.get_dimension()
    assert dim == 384

    vectors = shared_embedder.embed_texts(
        [
            "Senior Python developer with FastAPI and ChromaDB experience.",
            "",
            "   ",
        ]
    )
    assert len(vectors) == 3
    assert len(vectors[0]) == 384
    assert any(v != 0.0 for v in vectors[0])
    assert all(v == 0.0 for v in vectors[1])
    assert all(v == 0.0 for v in vectors[2])


def test_chromadb_persistence_across_restarts(
    local_tmp_dir: Path,
    shared_embedder: EmbeddingService,
):
    persist_dir = str(local_tmp_dir / "persistent_chroma")
    candidate_id = "11111111-1111-1111-1111-111111111111"

    # First application instance writes resume & chunks
    store_one = VectorStoreService(persist_dir=persist_dir)
    store_one.save_resume(
        candidate_id=candidate_id,
        original_filename="persisted.pdf",
        file_hash="a" * 64,
        extraction_status="completed",
        total_pages=1,
        extracted_text="SKILLS\nPython, ChromaDB",
        cleaned_text="SKILLS\nPython, ChromaDB",
        pages=[(1, "SKILLS\nPython, ChromaDB")],
    )
    embeddings = shared_embedder.embed_texts(["Python, ChromaDB"])
    store_one.replace_candidate_chunks(
        candidate_id=candidate_id,
        chunks=[
            {
                "original_filename": "persisted.pdf",
                "section_name": "Skills",
                "section_order": 1,
                "chunk_order": 1,
                "page_start": 1,
                "page_end": 1,
                "word_count": 2,
                "text": "Python, ChromaDB",
            }
        ],
        embeddings=embeddings,
    )
    del store_one

    # Second application instance (simulating restart) reads back from disk
    store_two = VectorStoreService(persist_dir=persist_dir)
    restored_resume = store_two.get_resume(candidate_id)
    assert restored_resume is not None
    assert restored_resume.original_filename == "persisted.pdf"

    restored_chunks = store_two.get_candidate_chunks(candidate_id, include_embeddings=True)
    assert len(restored_chunks) == 1
    assert restored_chunks[0].text == "Python, ChromaDB"
    assert len(restored_chunks[0].embedding or []) == 384
