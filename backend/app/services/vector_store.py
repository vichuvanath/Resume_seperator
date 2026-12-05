"""ChromaDB persistent vector and document storage service."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import chromadb

from app.config import settings


class VectorStoreError(Exception):
    """Raised when a ChromaDB operation or validation fails."""


@dataclass(frozen=True)
class StoredPage:
    """Page record retrieved from ChromaDB."""

    id: str
    page_number: int
    page_text: str


@dataclass(frozen=True)
class StoredResume:
    """Candidate resume record retrieved from ChromaDB."""

    id: str
    original_filename: str
    file_hash: str
    upload_timestamp: str
    extraction_status: str
    total_pages: int
    extracted_text: str
    cleaned_text: str
    pages: list[StoredPage]


@dataclass(frozen=True)
class StoredChunk:
    """Chunk record retrieved from ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    embedding: Optional[list[float]] = None


class VectorStoreService:
    """Manages all persistent storage in ChromaDB (resumes, pages, and chunks)."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embedding_dimension: Optional[int] = None,
        insert_batch_size: Optional[int] = None,
    ) -> None:
        self.persist_dir = str(persist_dir or settings.chroma_persist_dir)
        self.embedding_dimension = embedding_dimension or settings.embedding_dimension
        self.insert_batch_size = insert_batch_size or settings.chroma_insert_batch_size

        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.persist_dir)

        self._resumes = self._client.get_or_create_collection(
            name=settings.chroma_resumes_collection,
            metadata={"description": "Stage 1 candidate resume metadata and cleaned text"},
        )
        self._pages = self._client.get_or_create_collection(
            name=settings.chroma_pages_collection,
            metadata={"description": "Stage 1 page-level extracted resume text"},
        )
        self._chunks = self._client.get_or_create_collection(
            name=settings.chroma_chunks_collection,
            metadata={"hnsw:space": "cosine", "description": "Stage 2 resume chunks and embeddings"},
        )

    def _placeholder_embedding(self) -> list[float]:
        """Zero vector for non-semantic metadata collections so ChromaDB never downloads ONNX."""
        return [0.0] * self.embedding_dimension

    # ------------------------------------------------------------------
    # Stage 1 Resume & Page Persistence (ChromaDB-only)
    # ------------------------------------------------------------------

    def get_resume_id_by_hash(self, file_hash: str) -> Optional[str]:
        """Return existing candidate_id if a resume with the same SHA-256 hash exists."""
        result = self._resumes.get(where={"file_hash": file_hash}, include=["metadatas"])
        ids = result.get("ids") or []
        return str(ids[0]) if ids else None

    def save_resume(
        self,
        candidate_id: str,
        original_filename: str,
        file_hash: str,
        extraction_status: str,
        total_pages: int,
        extracted_text: str,
        cleaned_text: str,
        pages: list[tuple[int, str]],
    ) -> StoredResume:
        """Persist a candidate resume and its page-level text in ChromaDB."""
        upload_timestamp = datetime.now(timezone.utc).isoformat()
        placeholder = self._placeholder_embedding()

        self._resumes.upsert(
            ids=[candidate_id],
            documents=[cleaned_text or extracted_text or ""],
            embeddings=[placeholder],
            metadatas=[
                {
                    "candidate_id": str(candidate_id),
                    "original_filename": str(original_filename),
                    "file_hash": str(file_hash),
                    "upload_timestamp": upload_timestamp,
                    "extraction_status": str(extraction_status),
                    "total_pages": int(total_pages),
                    "extracted_text": str(extracted_text),
                }
            ],
        )

        if pages:
            page_ids = [f"{candidate_id}::page::{page_num}" for page_num, _ in pages]
            page_docs = [page_text for _, page_text in pages]
            page_metas = [
                {
                    "candidate_id": str(candidate_id),
                    "page_number": int(page_num),
                }
                for page_num, _ in pages
            ]
            page_embeddings = [placeholder for _ in pages]
            self._pages.upsert(
                ids=page_ids,
                documents=page_docs,
                embeddings=page_embeddings,
                metadatas=page_metas,
            )

        stored_pages = [
            StoredPage(
                id=f"{candidate_id}::page::{page_num}",
                page_number=page_num,
                page_text=page_text,
            )
            for page_num, page_text in sorted(pages, key=lambda p: p[0])
        ]
        return StoredResume(
            id=candidate_id,
            original_filename=original_filename,
            file_hash=file_hash,
            upload_timestamp=upload_timestamp,
            extraction_status=extraction_status,
            total_pages=total_pages,
            extracted_text=extracted_text,
            cleaned_text=cleaned_text,
            pages=stored_pages,
        )

    def get_resume(self, candidate_id: str, include_pages: bool = True) -> Optional[StoredResume]:
        """Fetch a single candidate resume and optionally its pages from ChromaDB."""
        res = self._resumes.get(ids=[candidate_id], include=["documents", "metadatas"])
        ids = res.get("ids") or []
        if not ids:
            return None

        meta = (res.get("metadatas") or [{}])[0] or {}
        doc = (res.get("documents") or [""])[0] or ""

        pages: list[StoredPage] = []
        if include_pages:
            page_res = self._pages.get(
                where={"candidate_id": str(candidate_id)},
                include=["documents", "metadatas"],
            )
            p_ids = page_res.get("ids") or []
            p_docs = page_res.get("documents") or []
            p_metas = page_res.get("metadatas") or []
            for pid, pdoc, pmeta in zip(p_ids, p_docs, p_metas):
                pages.append(
                    StoredPage(
                        id=str(pid),
                        page_number=int((pmeta or {}).get("page_number", 0)),
                        page_text=str(pdoc or ""),
                    )
                )
            pages.sort(key=lambda p: p.page_number)

        extraction_status = str(meta.get("extraction_status", ""))
        cleaned_text = "" if extraction_status == "ocr_required" else str(doc)

        return StoredResume(
            id=str(ids[0]),
            original_filename=str(meta.get("original_filename", "")),
            file_hash=str(meta.get("file_hash", "")),
            upload_timestamp=str(meta.get("upload_timestamp", "")),
            extraction_status=extraction_status,
            total_pages=int(meta.get("total_pages", 0)),
            extracted_text=str(meta.get("extracted_text", "")),
            cleaned_text=cleaned_text,
            pages=pages,
        )

    def list_resumes(self, skip: int = 0, limit: int = 100) -> tuple[int, list[StoredResume]]:
        """List all stored resumes ordered by upload_timestamp descending."""
        res = self._resumes.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        items: list[StoredResume] = []
        for cid, doc, meta in zip(ids, docs, metas):
            m = meta or {}
            status = str(m.get("extraction_status", ""))
            items.append(
                StoredResume(
                    id=str(cid),
                    original_filename=str(m.get("original_filename", "")),
                    file_hash=str(m.get("file_hash", "")),
                    upload_timestamp=str(m.get("upload_timestamp", "")),
                    extraction_status=status,
                    total_pages=int(m.get("total_pages", 0)),
                    extracted_text=str(m.get("extracted_text", "")),
                    cleaned_text="" if status == "ocr_required" else str(doc or ""),
                    pages=[],
                )
            )

        items.sort(key=lambda r: r.upload_timestamp, reverse=True)
        total = len(items)
        return total, items[skip : skip + limit]

    # ------------------------------------------------------------------
    # Stage 2 Chunk Vector Storage (resume_chunks collection)
    # ------------------------------------------------------------------

    @staticmethod
    def build_chunk_id(candidate_id: str, chunk_order: int) -> str:
        """Build a deterministic unique chunk ID from candidate_id and chunk_order."""
        return f"{candidate_id}::chunk::{chunk_order}"

    def _validate_embeddings(self, embeddings: list[list[float]], expected_count: int) -> None:
        """Validate embedding count and vector dimensions before ChromaDB insertion."""
        if len(embeddings) != expected_count:
            raise VectorStoreError(
                f"Embedding count mismatch: expected {expected_count}, got {len(embeddings)}."
            )
        for idx, vec in enumerate(embeddings):
            if len(vec) != self.embedding_dimension:
                raise VectorStoreError(
                    f"Invalid embedding dimension at index {idx}: "
                    f"expected {self.embedding_dimension}, got {len(vec)}."
                )

    @staticmethod
    def _sanitize_metadata(raw_meta: dict[str, Any]) -> dict[str, str | int | float | bool]:
        """Ensure all metadata values use ChromaDB-supported primitive types."""
        sanitized: dict[str, str | int | float | bool] = {}
        for key, value in raw_meta.items():
            if isinstance(value, bool):
                sanitized[key] = value
            elif isinstance(value, int):
                sanitized[key] = value
            elif isinstance(value, float):
                sanitized[key] = value
            elif value is None:
                sanitized[key] = ""
            else:
                sanitized[key] = str(value)
        return sanitized

    def replace_candidate_chunks(
        self,
        candidate_id: str,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> list[str]:
        """Safely replace all chunks for a candidate in batches without duplicates."""
        self._validate_embeddings(embeddings, len(chunks))

        # Delete existing chunks for this candidate so reprocessing never leaves stale chunks
        self._chunks.delete(where={"candidate_id": str(candidate_id)})

        if not chunks:
            return []

        processing_ts = datetime.now(timezone.utc).isoformat()
        chunk_ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []

        for chunk in chunks:
            chunk_order = int(chunk["chunk_order"])
            cid = self.build_chunk_id(str(candidate_id), chunk_order)
            chunk_ids.append(cid)
            documents.append(str(chunk["text"]))
            metadatas.append(
                self._sanitize_metadata(
                    {
                        "candidate_id": str(candidate_id),
                        "original_filename": str(chunk["original_filename"]),
                        "section_name": str(chunk["section_name"]),
                        "section_order": int(chunk["section_order"]),
                        "chunk_order": chunk_order,
                        "page_start": int(chunk["page_start"]),
                        "page_end": int(chunk["page_end"]),
                        "word_count": int(chunk["word_count"]),
                        "processing_timestamp": processing_ts,
                    }
                )
            )

        batch_size = max(1, self.insert_batch_size)
        for start in range(0, len(chunk_ids), batch_size):
            end = start + batch_size
            self._chunks.upsert(
                ids=chunk_ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

        return chunk_ids

    def get_candidate_chunks(
        self,
        candidate_id: str,
        include_embeddings: bool = False,
    ) -> list[StoredChunk]:
        """Retrieve all chunks for a candidate using ChromaDB metadata filtering."""
        include = ["documents", "metadatas"]
        if include_embeddings:
            include.append("embeddings")

        res = self._chunks.get(
            where={"candidate_id": str(candidate_id)},
            include=include,
        )
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        embs = res.get("embeddings")
        if embs is None:
            embs = [None] * len(ids)

        chunks: list[StoredChunk] = []
        for cid, doc, meta, emb in zip(ids, docs, metas, embs):
            emb_list = [float(x) for x in emb] if emb is not None else None
            chunks.append(
                StoredChunk(
                    chunk_id=str(cid),
                    text=str(doc or ""),
                    metadata=dict(meta or {}),
                    embedding=emb_list,
                )
            )

        chunks.sort(key=lambda c: int(c.metadata.get("chunk_order", 0)))
        return chunks

    def get_chunk_by_id(
        self,
        candidate_id: str,
        chunk_id: str,
        include_embedding: bool = False,
    ) -> Optional[StoredChunk]:
        """Retrieve a specific chunk by ID and verify it belongs to candidate_id."""
        include = ["documents", "metadatas"]
        if include_embedding:
            include.append("embeddings")

        res = self._chunks.get(ids=[chunk_id], include=include)
        ids = res.get("ids") or []
        if not ids:
            return None

        meta = dict((res.get("metadatas") or [{}])[0] or {})
        if str(meta.get("candidate_id", "")) != str(candidate_id):
            return None

        doc = str((res.get("documents") or [""])[0] or "")
        emb_raw = res.get("embeddings")
        emb = [float(x) for x in emb_raw[0]] if emb_raw is not None and len(emb_raw) > 0 else None
        return StoredChunk(
            chunk_id=str(ids[0]),
            text=doc,
            metadata=meta,
            embedding=emb,
        )

    def delete_candidate_data(self, candidate_id: str) -> None:
        """Delete a candidate's resume, pages, and all vector chunks from ChromaDB."""
        cid = str(candidate_id)
        self._chunks.delete(where={"candidate_id": cid})
        self._pages.delete(where={"candidate_id": cid})
        self._resumes.delete(ids=[cid])

    def get_collection_counts(self) -> tuple[int, int]:
        """Return (stored_resumes_count, stored_chunks_count) from ChromaDB."""
        return self._resumes.count(), self._chunks.count()

    def get_all_chunks(self) -> list[StoredChunk]:
        """Retrieve all stored chunks from ChromaDB (used to build the in-memory BM25 index)."""
        res = self._chunks.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        chunks: list[StoredChunk] = []
        for cid, doc, meta in zip(ids, docs, metas):
            chunks.append(
                StoredChunk(
                    chunk_id=str(cid),
                    text=str(doc or ""),
                    metadata=dict(meta or {}),
                    embedding=None,
                )
            )
        return chunks

    def query_chunks(
        self,
        query_embedding: list[float],
        n_results: int,
        where: Optional[dict[str, Any]] = None,
    ) -> list[tuple[StoredChunk, float]]:
        """Run ChromaDB vector similarity search on resume_chunks, returning (chunk, distance)."""
        total_chunks = self._chunks.count()
        if total_chunks == 0 or n_results <= 0:
            return []

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, total_chunks),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        try:
            res = self._chunks.query(**query_kwargs)
        except Exception:
            # ChromaDB raises if n_results > filtered count or no docs match where filter
            if where:
                filtered = self._chunks.get(where=where, include=["documents"])
                filtered_count = len(filtered.get("ids") or [])
                if filtered_count == 0:
                    return []
                query_kwargs["n_results"] = min(n_results, filtered_count)
                res = self._chunks.query(**query_kwargs)
            else:
                raise

        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: list[tuple[StoredChunk, float]] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            results.append(
                (
                    StoredChunk(
                        chunk_id=str(cid),
                        text=str(doc or ""),
                        metadata=dict(meta or {}),
                        embedding=None,
                    ),
                    float(dist),
                )
            )
        return results


_vector_store: Optional[VectorStoreService] = None


def get_vector_store() -> VectorStoreService:
    """Return the singleton VectorStoreService instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreService()
    return _vector_store


def reset_vector_store() -> None:
    """Reset the cached VectorStoreService singleton (useful for tests)."""
    global _vector_store
    _vector_store = None
