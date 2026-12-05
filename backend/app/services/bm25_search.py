"""In-memory BM25 keyword retrieval built from ChromaDB resume_chunks."""

import threading
from dataclasses import dataclass
from typing import Optional

from rank_bm25 import BM25Okapi

from app.config import settings
from app.services.vector_search import RetrievedChunk
from app.services.vector_store import StoredChunk, VectorStoreService
from app.utils.tokenizer import tokenize_for_bm25


@dataclass
class _IndexedChunk:
    chunk_id: str
    candidate_id: str
    original_filename: str
    section_name: str
    text: str
    page_start: int
    page_end: int
    tokens: list[str]


class BM25SearchService:
    """Thread-safe in-memory BM25 index backed by ChromaDB chunks."""

    def __init__(self, store: VectorStoreService) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._chunks: list[_IndexedChunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._is_built = False

    @property
    def is_built(self) -> bool:
        return self._is_built

    @property
    def indexed_chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def indexed_candidate_count(self) -> int:
        return len({c.candidate_id for c in self._chunks})

    def rebuild_index(self) -> tuple[int, int]:
        """Rebuild the in-memory BM25 index from ChromaDB resume_chunks."""
        raw_chunks: list[StoredChunk] = self._store.get_all_chunks()

        indexed: list[_IndexedChunk] = []
        corpus_tokens: list[list[str]] = []

        for ch in raw_chunks:
            meta = ch.metadata
            tokens = tokenize_for_bm25(ch.text)
            if not tokens:
                continue
            indexed.append(
                _IndexedChunk(
                    chunk_id=ch.chunk_id,
                    candidate_id=str(meta.get("candidate_id", "")),
                    original_filename=str(meta.get("original_filename", "")),
                    section_name=str(meta.get("section_name", "")),
                    text=ch.text,
                    page_start=int(meta.get("page_start", 1)),
                    page_end=int(meta.get("page_end", 1)),
                    tokens=tokens,
                )
            )
            corpus_tokens.append(tokens)

        with self._lock:
            self._chunks = indexed
            self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
            self._is_built = True

        return len(indexed), len({c.candidate_id for c in indexed})

    def ensure_built(self) -> None:
        """Build the BM25 index lazily if it has not been initialized yet."""
        if not self._is_built:
            self.rebuild_index()

    def search(
        self,
        query: str,
        limit: Optional[int] = None,
        sections: Optional[set[str]] = None,
        candidate_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks using BM25 keyword scoring."""
        self.ensure_built()
        top_n = limit if limit is not None else settings.bm25_retrieval_limit
        query_tokens = tokenize_for_bm25(query)

        if not query_tokens or top_n <= 0:
            return []

        with self._lock:
            if self._bm25 is None or not self._chunks:
                return []
            scores = self._bm25.get_scores(query_tokens)
            chunks_snapshot = list(self._chunks)

        candidate_set = set(candidate_ids) if candidate_ids else None
        scored_items: list[tuple[_IndexedChunk, float]] = []

        for chunk, score in zip(chunks_snapshot, scores):
            if score <= 0.0:
                continue
            if sections and chunk.section_name not in sections:
                continue
            if candidate_set and chunk.candidate_id not in candidate_set:
                continue
            scored_items.append((chunk, float(score)))

        scored_items.sort(key=lambda item: item[1], reverse=True)
        top_items = scored_items[:top_n]

        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                candidate_id=chunk.candidate_id,
                original_filename=chunk.original_filename,
                section_name=chunk.section_name,
                text=chunk.text,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                score=round(score, 6),
                rank=idx,
            )
            for idx, (chunk, score) in enumerate(top_items, start=1)
        ]
