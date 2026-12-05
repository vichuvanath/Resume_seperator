"""Local embedding generation service using Sentence Transformers (all-MiniLM-L6-v2)."""

import threading
from typing import Optional

from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingServiceError(Exception):
    """Raised when local embedding model loading or encoding fails."""


class EmbeddingService:
    """Thread-safe local embedding generator backed by SentenceTransformers."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        batch_size: Optional[int] = None,
        expected_dimension: Optional[int] = None,
        local_files_only: Optional[bool] = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model_name
        self.batch_size = batch_size or settings.embedding_batch_size
        self.expected_dimension = expected_dimension or settings.embedding_dimension
        self.local_files_only = (
            local_files_only if local_files_only is not None else settings.local_files_only
        )
        self._model: Optional[SentenceTransformer] = None
        self._lock = threading.Lock()

    def _get_model(self) -> SentenceTransformer:
        """Load the SentenceTransformer model locally, preferring cached offline files."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            try:
                # Always try local cache first so offline execution works seamlessly
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception as local_exc:
                if self.local_files_only:
                    raise EmbeddingServiceError(
                        f"Offline model '{self.model_name}' not found locally: {local_exc}"
                    ) from local_exc
                try:
                    self._model = SentenceTransformer(self.model_name, local_files_only=False)
                except Exception as exc:
                    raise EmbeddingServiceError(
                        f"Failed to load embedding model '{self.model_name}': {exc}"
                    ) from exc
            return self._model

    def get_dimension(self) -> int:
        """Return the model's embedding vector dimension."""
        model = self._get_model()
        dim = model.get_embedding_dimension()
        return int(dim) if dim is not None else self.expected_dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized local embeddings in batches, handling empty strings safely."""
        if not texts:
            return []

        model = self._get_model()
        dim = self.get_dimension()

        non_empty_indices = [idx for idx, text in enumerate(texts) if text and text.strip()]
        results: list[list[float]] = [[0.0] * dim for _ in texts]

        if not non_empty_indices:
            return results

        non_empty_texts = [texts[idx].strip() for idx in non_empty_indices]
        vectors = model.encode(
            non_empty_texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        for target_idx, vec in zip(non_empty_indices, vectors):
            vec_list = [float(x) for x in vec.tolist()]
            if len(vec_list) != self.expected_dimension:
                raise EmbeddingServiceError(
                    f"Embedding dimension mismatch: expected {self.expected_dimension}, "
                    f"got {len(vec_list)}."
                )
            results[target_idx] = vec_list

        return results


_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Return the singleton EmbeddingService instance."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
