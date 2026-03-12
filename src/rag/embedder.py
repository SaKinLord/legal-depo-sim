"""Embedding pipeline for the RAG system.

Uses all-MiniLM-L6-v2 (384-dim, ~80MB) on CPU. The GPU is reserved
exclusively for Qwen 3.5-4B via llama-server.
"""

from __future__ import annotations

import threading

import structlog
from sentence_transformers import SentenceTransformer

from src.graph.state import DocChunk

logger = structlog.get_logger()

_MODEL_NAME = "all-MiniLM-L6-v2"
_EMBEDDER: SentenceTransformer | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> SentenceTransformer:
    """Return the shared SentenceTransformer instance (CPU only).

    The model is loaded lazily on first call and cached for the
    lifetime of the process.  A threading lock prevents concurrent
    callers from loading the model twice.

    Returns:
        SentenceTransformer model producing 384-dim embeddings.
    """
    global _EMBEDDER
    if _EMBEDDER is None:
        with _embedder_lock:
            if _EMBEDDER is None:
                logger.info("loading_embedding_model", model=_MODEL_NAME, device="cpu")
                _EMBEDDER = SentenceTransformer(_MODEL_NAME, device="cpu")
    return _EMBEDDER


def embed_chunks(
    chunks: list[DocChunk],
) -> list[tuple[DocChunk, list[float]]]:
    """Compute embeddings for a batch of document chunks.

    Args:
        chunks: DocChunk dicts, each must have a 'text' field.

    Returns:
        List of (chunk, embedding_vector) tuples.
    """
    if not chunks:
        return []

    model = get_embedder()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, show_progress_bar=False)

    results = [
        (chunk, embedding.tolist()) for chunk, embedding in zip(chunks, embeddings)
    ]
    logger.info("embedded_chunks", count=len(results), dim=len(results[0][1]))
    return results


def embed_query(text: str) -> list[float]:
    """Compute embedding for a single query string.

    Args:
        text: The query text to embed.

    Returns:
        384-dim embedding vector as a list of floats.
    """
    model = get_embedder()
    embedding = model.encode(text, show_progress_bar=False)
    return embedding.tolist()
