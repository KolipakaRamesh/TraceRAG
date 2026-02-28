"""DOCX parser using python-docx."""
import io
from docx import Document
from typing import List, Tuple


def parse_docx(file_bytes: bytes, filename: str) -> List[Tuple[str, int]]:
    """
    Returns list of (paragraph_block_text, pseudo_page_number) tuples.
    Groups paragraphs into pseudo-pages of ~40 paragraphs each to mimic
    page-based chunking for consistent metadata.
    """
    doc = Document(io.BytesIO(file_bytes))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    
    PAGE_SIZE = 40  # paragraphs per pseudo-page
    results: List[Tuple[str, int]] = []
    for page_num, i in enumerate(range(0, len(paragraphs), PAGE_SIZE), start=1):
        block = "\n".join(paragraphs[i : i + PAGE_SIZE])
        if block:
            results.append((block, page_num))
    return results
