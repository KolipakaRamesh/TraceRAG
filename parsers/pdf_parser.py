"""PDF parser using PyMuPDF (fitz) — streams page-by-page to minimize RAM usage."""
import fitz  # PyMuPDF
from models.chunk import ChunkMetadata
from typing import List, Tuple


def parse_pdf(file_bytes: bytes, filename: str) -> List[Tuple[str, int]]:
    """
    Returns a list of (page_text, page_number) tuples.
    Streams each page individually to avoid loading the full doc into RAM.
    """
    results: List[Tuple[str, int]] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                results.append((text, page_num))
    return results
