"""Chunks route: GET /api/chunks — returns all indexed chunks with metadata."""
from fastapi import APIRouter
from services.vector_store import get_all_metadata
from logging_config.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.get("/chunks", summary="List all indexed chunks")
async def list_chunks():
    """
    Returns all chunks currently stored in the FAISS index,
    grouped by source document.
    """
    metadata = get_all_metadata()
    total = len(metadata)

    # Group by source document
    docs: dict[str, list] = {}
    for i, m in enumerate(metadata):
        src = m.get("source", "unknown")
        docs.setdefault(src, [])
        docs[src].append({
            "index": i,
            "chunk_id": m.get("chunk_id", str(i)),
            "source": src,
            "page": m.get("page", 0),
            "text": m.get("text", ""),
        })

    logger.info("chunks_listed", total=total, documents=len(docs))
    return {
        "total_chunks": total,
        "documents": [
            {"source": src, "chunk_count": len(chunks), "chunks": chunks}
            for src, chunks in docs.items()
        ],
    }
