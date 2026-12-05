"""FastAPI application entrypoint for Resume Search Engine (Stages 1, 2, and 3)."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.routes.chunks import router as chunks_router
from app.routes.resumes import router as resumes_router
from app.routes.search import router as search_router
from app.services.search_service import get_bm25_service
from app.services.vector_store import get_vector_store

_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize ChromaDB PersistentClient and build in-memory BM25 index on startup."""
    store = get_vector_store()
    get_bm25_service(store).ensure_built()
    yield


app = FastAPI(
    title=settings.app_name,
    description=(
        "Local-first Resume Search Engine: PDF extraction, section detection, "
        "semantic chunking, local all-MiniLM-L6-v2 embeddings, ChromaDB storage, "
        "and hybrid Vector + BM25 (RRF) candidate ranking."
    ),
    version="3.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Health"], summary="Health check")
def health_check() -> dict[str, str]:
    """Basic service health check endpoint."""
    return {"status": "ok", "database": "chromadb"}


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the basic Resume Search Engine inspector UI."""
    return FileResponse(_FRONTEND_DIR / "index.html")


if _FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")

app.include_router(resumes_router)
app.include_router(chunks_router)
app.include_router(search_router)
