# Resume Search Engine (Stage 1 & Stage 2)

Local-first resume ingestion, deterministic section detection, semantic section-based chunking, local `all-MiniLM-L6-v2` embeddings, and persistent vector storage using **ChromaDB** as the sole persistent database — with zero external AI APIs, LLMs, or traditional SQL/NoSQL databases.

## Project Structure

```text
backend/
├── app/
│   ├── main.py                      # FastAPI app & ChromaDB startup initialization
│   ├── config.py                    # Configurable chunking, embedding & ChromaDB settings
│   ├── schemas.py                   # Pydantic request/response schemas
│   ├── routes/
│   │   ├── resumes.py               # Stage 1 ingestion + DELETE + /process-all
│   │   └── chunks.py                # Stage 2 /process, /sections, /chunks endpoints
│   ├── services/
│   │   ├── pdf_extractor.py         # PyMuPDF page-by-page extraction
│   │   ├── text_cleaner.py          # Whitespace/newline normalization
│   │   ├── section_detector.py      # Deterministic rule-based section detection
│   │   ├── chunker.py               # Semantic + section-based chunking
│   │   ├── embedding_service.py     # Local SentenceTransformer (all-MiniLM-L6-v2)
│   │   ├── vector_store.py          # ChromaDB PersistentClient (resumes, pages, resume_chunks)
│   │   └── resume_service.py        # End-to-end orchestration
│   └── utils/
│       ├── file_validation.py       # PDF validation & SHA-256 hashing
│       ├── heading_patterns.py      # Heading dictionaries & regex normalization
│       └── text_splitter.py         # Paragraph/sentence splitting & cosine similarity
├── tests/
│   ├── conftest.py
│   ├── test_pdf_extractor.py
│   ├── test_text_cleaner.py
│   ├── test_section_detector.py
│   ├── test_chunker.py
│   ├── test_embedding_and_chromadb.py
│   ├── test_resumes_api.py
│   └── test_stage2_api.py
├── requirements.txt
└── .env.example
chroma_data/                         # Persistent local ChromaDB storage
```

## Setup & Installation

1. **Create and activate a virtual environment** (recommended):
   ```bash
   cd backend
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Key configurable settings in `.env`:
   - `CHROMA_PERSIST_DIR=../chroma_data`
   - `EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2`
   - `LOCAL_FILES_ONLY=false` (set `true` for strict offline mode once cached)
   - `MAX_CHUNK_WORDS=500`, `MIN_CHUNK_WORDS=50`, `CHUNK_OVERLAP_WORDS=50`
   - `SEMANTIC_CHUNKING_ENABLED=true`, `SEMANTIC_SIMILARITY_THRESHOLD=0.45`

4. **Run the API server**:
   ```bash
   uvicorn app.main:app --reload
   ```
   Swagger UI is available at `http://127.0.0.1:8000/docs`.

## API Endpoints

### Stage 1 (ChromaDB-backed)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/resumes/upload` | Upload a single PDF resume |
| `POST` | `/resumes/bulk-upload` | Upload multiple PDFs independently |
| `GET` | `/resumes` | List uploaded candidates |
| `GET` | `/resumes/{candidate_id}` | Get candidate details and page-level text |
| `GET` | `/resumes/{candidate_id}/text` | Get cleaned text with page breakdown |
| `DELETE` | `/resumes/{candidate_id}` | Delete candidate, pages, and all ChromaDB vector chunks |

### Stage 2 (Sections, Semantic Chunks & Vectors)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/resumes/{candidate_id}/process` | Detect sections, semantically chunk, embed locally, and store in `resume_chunks` |
| `POST` | `/resumes/process-all` | Process all eligible resumes in ChromaDB |
| `GET` | `/resumes/{candidate_id}/sections` | Return detected section names and content |
| `GET` | `/resumes/{candidate_id}/chunks` | Retrieve all chunks for a candidate via ChromaDB metadata filtering |
| `GET` | `/resumes/{candidate_id}/chunks/{chunk_id}` | Retrieve a specific chunk |

### Stage 3 (Hybrid Search, RRF & Candidate Ranking)
| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/search/resumes` | Hybrid search (ChromaDB vector + BM25 + RRF + candidate ranking) |
| `POST` | `/search/vector` | Vector similarity search only |
| `POST` | `/search/keyword` | BM25 keyword search only |
| `GET` | `/search/candidates/{candidate_id}` | Retrieve candidate metadata and all chunks |
| `POST` | `/search/rebuild-index` | Rebuild in-memory BM25 index from ChromaDB |
| `GET` | `/search/health` | ChromaDB, embedding model, and BM25 index health |

Example search request (`POST /search/resumes`):
```json
{
  "query": "Find Python developers with FastAPI and PostgreSQL experience",
  "top_k": 10,
  "filters": {
    "sections": ["skills", "experience", "projects"]
  }
}
```

## Running Tests

From `backend/`:
```bash
pytest -v
```
