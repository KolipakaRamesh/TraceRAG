"""Upload route: POST /api/upload"""
import time
from fastapi import APIRouter, UploadFile, File, HTTPException
from models.query import UploadResponse
from services.upload_service import process_upload
from logging_config.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post("/upload", response_model=UploadResponse, summary="Upload a document for indexing")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF, DOCX, or TXT file. The file will be parsed, chunked,
    embedded via nomic-embed-text, and stored in FAISS.
    """
    start = time.perf_counter()

    if not file.filename:
        raise HTTPException(400, "Filename is required.")

    content = await file.read()
    if not content:
        raise HTTPException(422, "Uploaded file is empty.")

    result = process_upload(file.filename, content)
    latency_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "upload_route_complete",
        filename=result["filename"],
        chunk_count=result["chunk_count"],
        latency_ms=round(latency_ms, 2),
    )

    return UploadResponse(
        doc_id=result["doc_id"],
        filename=result["filename"],
        chunk_count=result["chunk_count"],
        latency_ms=round(latency_ms, 2),
        message=f"Successfully indexed {result['chunk_count']} chunks from '{result['filename']}'.",
    )
