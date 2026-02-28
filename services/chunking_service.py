"""Chunking service: splits parsed page text into overlapping chunks with metadata."""
import hashlib
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from models.chunk import Chunk, ChunkMetadata
from config.settings import settings


def _hash_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()[:16]


def chunk_pages(
    pages: List[tuple[str, int]],
    filename: str,
) -> List[Chunk]:
    """
    Args:
        pages: list of (page_text, page_number) from parsers
        filename: original uploaded filename

    Returns:
        List of Chunk objects with full metadata
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: List[Chunk] = []
    for page_text, page_num in pages:
        splits = splitter.split_text(page_text)
        char_cursor = 0

        for split_text in splits:
            char_start = page_text.find(split_text, char_cursor)
            char_end = char_start + len(split_text) if char_start >= 0 else 0
            char_cursor = max(char_end - settings.chunk_overlap, 0)

            metadata = ChunkMetadata(
                source=filename,
                page=page_num,
                char_start=max(char_start, 0),
                char_end=char_end,
                doc_hash=_hash_text(split_text),
            )
            chunks.append(Chunk(text=split_text, metadata=metadata))

    return chunks
