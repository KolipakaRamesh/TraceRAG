"""Embedding service: batch-embeds text using nomic-embed-text via Ollama."""
import ollama
from typing import List
from langsmith import traceable
from config.settings import settings
from logging_config.logger import get_logger

logger = get_logger(__name__)


@traceable(name="embed_texts", run_type="embedding")
def embed_texts(texts: List[str], prefix: str = "search_document: ") -> List[List[float]]:
    """
    Embeds a list of texts in batches to respect RAM limits.
    Returns list of embedding vectors (768-dim for nomic-embed-text).

    Args:
        texts: Raw text strings (no prefix applied yet).
        prefix: nomic-embed-text task prefix.
                Use "search_document: " for document chunks (default).
                Use "search_query: "    for query strings.
    """
    if not texts:
        return []

    # nomic-embed-text REQUIRES task prefixes for optimal performance.
    # The prefix is applied here — callers must NOT pre-apply it.
    prefixed_texts = [f"{prefix}{t}" for t in texts]

    all_embeddings: List[List[float]] = []
    batch_size = settings.embed_batch_size
    client = ollama.Client(host=settings.ollama_base_url)

    for i in range(0, len(prefixed_texts), batch_size):
        batch = prefixed_texts[i : i + batch_size]
        try:
            response = client.embed(
                model=settings.embed_model,
                input=batch,
            )
            batch_embeddings = response.embeddings
            all_embeddings.extend(batch_embeddings)
            logger.debug(
                "batch_embedded",
                batch_num=i // batch_size + 1,
                batch_size=len(batch),
            )
        except Exception as e:
            logger.error("embedding_failure", batch_start=i, error=str(e))
            raise RuntimeError(f"Embedding failed at batch {i // batch_size + 1}: {e}") from e

    return all_embeddings


@traceable(name="embed_query", run_type="embedding")
def embed_query(query: str) -> List[float]:
    """Embeds a single query string with the search_query: prefix."""
    # Pass raw query; embed_texts applies the prefix — no double-prefixing.
    results = embed_texts([query.strip()], prefix="search_query: ")
    return results[0]
