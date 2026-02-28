"""Upload service: validates file, dispatches to parser, chunks, embeds, stores."""
import re
import hashlib
import uuid
from pathlib import Path
from fastapi import HTTPException, UploadFile
from config.settings import settings
from parsers.pdf_parser import parse_pdf
from parsers.docx_parser import parse_docx
from parsers.txt_parser import parse_txt
from services.chunking_service import chunk_pages
from services.embedding_service import embed_texts
from services.vector_store import add_chunks
from logging_config.logger import get_logger

logger = get_logger(__name__)

MAGIC_BYTES = {
    ".pdf": b"%PDF",
    ".docx": b"PK",  # DOCX is a ZIP archive
}


def validate_file(filename: str, content: bytes) -> str:
    """Validates extension, size, and magic bytes. Returns lowercased extension."""
    ext = Path(filename).suffix.lower()

    if ext not in settings.allowed_extensions:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {settings.allowed_extensions}")

    if len(content) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max size: {settings.max_file_size_mb}MB")

    if ext in MAGIC_BYTES:
        expected = MAGIC_BYTES[ext]
        if not content.startswith(expected):
            raise HTTPException(400, f"File content does not match expected format for {ext}")

    return ext


def sanitize_filename(filename: str) -> str:
    """Strips path traversal and special chars from filename."""
    name = Path(filename).name
    name = re.sub(r"[^\w.\-]", "_", name)
    return name


def process_upload(filename: str, content: bytes) -> dict:
    """
    End-to-end upload pipeline:
    validate → parse → chunk → embed → store in FAISS

    Returns: dict with doc_id, filename, chunk_count
    """
    filename = sanitize_filename(filename)
    ext = validate_file(filename, content)
    doc_id = str(uuid.uuid4())

    logger.info("upload_started", doc_id=doc_id, filename=filename, size_bytes=len(content))

    # 1. Parse
    if ext == ".pdf":
        pages = parse_pdf(content, filename)
    elif ext == ".docx":
        pages = parse_docx(content, filename)
    else:
        pages = parse_txt(content, filename)

    if not pages:
        raise HTTPException(422, "Document appears to be empty or unreadable.")

    # 2. Chunk
    chunks = chunk_pages(pages, filename)
    if not chunks:
        raise HTTPException(422, "No text content could be extracted for chunking.")

    # 3. Embed
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    # 4. Store
    add_chunks(chunks, embeddings)

    logger.info("upload_complete", doc_id=doc_id, filename=filename, chunk_count=len(chunks))
    return {"doc_id": doc_id, "filename": filename, "chunk_count": len(chunks)}
