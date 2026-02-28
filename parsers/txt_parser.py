"""Plain text parser with pseudo-page chunking."""
from typing import List, Tuple


def parse_txt(file_bytes: bytes, filename: str) -> List[Tuple[str, int]]:
    """
    Splits plain text into pseudo-pages by line count (~50 lines per page).
    """
    text = file_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    PAGE_SIZE = 50
    results: List[Tuple[str, int]] = []
    for page_num, i in enumerate(range(0, len(lines), PAGE_SIZE), start=1):
        block = "\n".join(lines[i : i + PAGE_SIZE]).strip()
        if block:
            results.append((block, page_num))

    if not results:
        results.append((text.strip(), 1))

    return results
