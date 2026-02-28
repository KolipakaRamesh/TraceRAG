"""
Vector store service: FAISS index management with persistence, backup, and metadata storage.
"""
import os
import json
import shutil
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import faiss

from models.chunk import Chunk
from config.settings import settings
from logging_config.logger import get_logger

logger = get_logger(__name__)

# Module-level cache: lazy-loaded on first use
_index: Optional[faiss.Index] = None
_metadata: List[dict] = []  # parallel list: _metadata[i] ↔ FAISS vector i


def _index_path() -> Path:
    return Path(settings.faiss_index_path)


def _meta_path() -> Path:
    return Path(settings.metadata_dir) / "chunks_metadata.json"


def _ensure_dirs() -> None:
    _index_path().parent.mkdir(parents=True, exist_ok=True)
    _meta_path().parent.mkdir(parents=True, exist_ok=True)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize so inner product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    return vectors / norms


def load_index() -> faiss.Index:
    """Lazy-loads FAISS index from disk, or creates a fresh one."""
    global _index, _metadata
    if _index is not None:
        return _index

    _ensure_dirs()
    idx_path = _index_path()
    meta_path = _meta_path()

    if idx_path.exists():
        try:
            _index = faiss.read_index(str(idx_path))
            logger.info("faiss_index_loaded", path=str(idx_path), total=_index.ntotal)
        except Exception as e:
            logger.error("faiss_index_corrupt", error=str(e))
            backup = str(idx_path) + ".bak"
            if os.path.exists(backup):
                logger.warning("restoring_from_backup", backup=backup)
                _index = faiss.read_index(backup)
            else:
                logger.warning("creating_fresh_index")
                _index = faiss.IndexFlatIP(settings.embedding_dim)
    else:
        logger.info("faiss_index_not_found_creating_new")
        _index = faiss.IndexFlatIP(settings.embedding_dim)

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            _metadata = json.load(f)
    else:
        _metadata = []

    return _index


def _save_index() -> None:
    """Persists index to disk with backup rotation."""
    idx_path = _index_path()
    backup = str(idx_path) + ".bak"

    if idx_path.exists():
        shutil.copy2(str(idx_path), backup)  # backup before overwrite

    faiss.write_index(_index, str(idx_path))

    with open(_meta_path(), "w", encoding="utf-8") as f:
        json.dump(_metadata, f, ensure_ascii=False, indent=2)

    logger.info("faiss_index_saved", total=_index.ntotal)


def add_chunks(chunks: List[Chunk], embeddings: List[List[float]]) -> None:
    """Adds chunks and their embeddings to the FAISS index."""
    global _index, _metadata

    index = load_index()
    vectors = np.array(embeddings, dtype=np.float32)
    vectors = _normalize(vectors)
    index.add(vectors)

    for chunk in chunks:
        meta = chunk.metadata.model_dump()
        meta["text"] = chunk.text  # store verbatim text for retrieval transparency
        _metadata.append(meta)

    _save_index()
    logger.info("chunks_added", count=len(chunks), total=index.ntotal)


def search(
    query_vector: List[float],
    k: int = 5,
) -> List[Tuple[int, float]]:
    """
    Returns list of (metadata_index, cosine_similarity_score) tuples.
    """
    index = load_index()
    if index.ntotal == 0:
        return []

    vec = np.array([query_vector], dtype=np.float32)
    vec = _normalize(vec)

    actual_k = min(k, index.ntotal)
    scores, indices = index.search(vec, actual_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append((int(idx), float(score)))

    return results


def get_metadata(idx: int) -> Optional[dict]:
    """Returns metadata dict for a given FAISS vector index."""
    if 0 <= idx < len(_metadata):
        return _metadata[idx]
    return None


def reset_index() -> None:
    """Clears the in-memory index (does not delete files)."""
    global _index, _metadata
    _index = None
    _metadata = []


def get_all_metadata() -> List[dict]:
    """Returns a copy of all stored chunk metadata."""
    load_index()  # ensure loaded
    return list(_metadata)

