"""Application configuration for Resume Search Engine (Stages 1, 2, and 3)."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_CHROMA_DIR = str(Path(__file__).resolve().parents[2] / "chroma_data")


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    app_name: str = "Resume Search Engine"
    debug: bool = False
    max_file_size_mb: int = 10

    # ChromaDB persistent storage
    chroma_persist_dir: str = _DEFAULT_CHROMA_DIR
    chroma_resumes_collection: str = "resumes"
    chroma_pages_collection: str = "resume_pages"
    chroma_chunks_collection: str = "resume_chunks"
    chroma_insert_batch_size: int = 100

    # Local SentenceTransformer embedding settings
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 32
    local_files_only: bool = False

    # Section-based & semantic chunking configuration
    max_chunk_words: int = 500
    min_chunk_words: int = 50
    chunk_overlap_words: int = 50
    semantic_chunking_enabled: bool = True
    semantic_similarity_threshold: float = 0.45

    # Stage 3 Search, Hybrid Retrieval & Candidate Ranking settings
    default_top_k: int = 10
    vector_retrieval_limit: int = 50
    bm25_retrieval_limit: int = 50
    rrf_k: int = 60
    rank_weight_top_rrf: float = 0.50
    rank_weight_additional_chunks: float = 0.15
    rank_weight_skill_match: float = 0.25
    rank_weight_experience_section: float = 0.10
    max_additional_chunks_for_bonus: int = 3
    skill_exact_match_weight: float = 1.0
    skill_alias_match_weight: float = 0.9

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


settings = Settings()
