"""Retrieval layer: top-k FAISS search with similarity threshold filtering."""
import re
from typing import List
from langsmith import traceable
from config.settings import settings
from services.vector_store import search, get_metadata
from services.embedding_service import embed_query
from models.retrieval import RetrievedContext
from logging_config.logger import get_logger

logger = get_logger(__name__)

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|previous\s+|above\s+)?instructions",
    r"system\s+prompt",
    r"you\s+are\s+now",
    r"disregard",
    r"forget\s+everything",
    r"act\s+as\s+",
    r"pretend\s+you",
    r"jailbreak",
]


def sanitize_query(query: str) -> str:
    """Detects prompt injection patterns and caps query length."""
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            raise ValueError(f"Query contains disallowed patterns.")
    return query.strip()[:1000]


@traceable(name="retrieve", run_type="retriever")
def retrieve(
    query: str,
    k: int | None = None,
    min_similarity: float | None = None,
) -> List[RetrievedContext]:
    """
    Embeds query, searches FAISS, filters by similarity threshold.
    Returns ordered list of RetrievedContext objects.
    """
    k = k or settings.top_k
    threshold = min_similarity if min_similarity is not None else settings.min_similarity

    query = sanitize_query(query)
    query_vec = embed_query(query)

    raw_results = search(query_vec, k=k)
    raw_scores = [(idx, round(score, 4)) for idx, score in raw_results]
    logger.info("faiss_search_complete", raw_count=len(raw_results), k=k, threshold=threshold, raw_scores=raw_scores)

    contexts: List[RetrievedContext] = []
    for idx, score in raw_results:
        if score < threshold:
            continue
        meta = get_metadata(idx)
        if meta is None:
            continue
        contexts.append(
            RetrievedContext(
                source=meta.get("source", "unknown"),
                page=meta.get("page", 0),
                chunk_id=meta.get("chunk_id", str(idx)),
                similarity_score=round(score, 4),
                text=meta.get("text", ""),  # stored in metadata for retrieval transparency
            )
        )

    logger.info("retrieval_complete", returned=len(contexts))
    return contexts
