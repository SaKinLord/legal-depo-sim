"""Document chunking for the RAG pipeline.

Splits documents into chunks of max 250 tokens with 1-sentence
overlap between consecutive chunks. Two chunks at 250 tokens each
fit within the 500-token RAG context budget (top_k=2).
"""

from __future__ import annotations

import re

import structlog

from src.graph.state import DocChunk

logger = structlog.get_logger()

_MAX_CHUNK_TOKENS = 250
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def _count_tokens(text: str) -> int:
    """Approximate token count via whitespace splitting.

    Args:
        text: Input string.

    Returns:
        Number of whitespace-separated words (proxy for tokens).
    """
    return len(text.split())


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences on punctuation boundaries.

    Args:
        text: Paragraph or block of text.

    Returns:
        List of sentence strings.
    """
    parts = _SENTENCE_RE.split(text.strip())
    return [s.strip() for s in parts if s.strip()]


def _split_paragraphs(text: str) -> list[str]:
    """Split text on blank lines.

    Args:
        text: Full document text.

    Returns:
        List of paragraph strings.
    """
    parts = _PARAGRAPH_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_document(text: str, metadata: dict) -> list[DocChunk]:
    """Split document text into chunks with metadata.

    Algorithm:
        1. Split on paragraph boundaries, then into sentences.
        2. Greedily pack sentences into chunks of max 250 tokens.
        3. Each new chunk starts with the last sentence of the
           previous chunk (1-sentence overlap).

    Args:
        text: Full document text to chunk.
        metadata: Must contain 'source_doc'. Optionally 'exhibit_id',
            'page_number'.

    Returns:
        Ordered list of DocChunk dicts ready for embedding and storage.
    """
    paragraphs = _split_paragraphs(text)
    all_sentences: list[str] = []
    for para in paragraphs:
        all_sentences.extend(_split_sentences(para))

    if not all_sentences:
        return []

    # Greedily pack sentences into chunks with 1-sentence overlap
    raw_chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in all_sentences:
        sent_tokens = _count_tokens(sentence)

        if current and current_tokens + sent_tokens > _MAX_CHUNK_TOKENS:
            raw_chunks.append(" ".join(current))
            overlap = current[-1]
            current = [overlap]
            current_tokens = _count_tokens(overlap)

        current.append(sentence)
        current_tokens += sent_tokens

    if current:
        raw_chunks.append(" ".join(current))

    # Build DocChunk list
    source_doc = metadata.get("source_doc", "unknown")
    exhibit_id = metadata.get("exhibit_id", source_doc)
    page_number = metadata.get("page_number")

    chunks: list[DocChunk] = []
    for i, chunk_text in enumerate(raw_chunks):
        chunk: DocChunk = {
            "exhibit_id": exhibit_id,
            "text": chunk_text,
            "relevance_score": 0.0,
            "source_doc": source_doc,
            "chunk_index": i,
        }
        if page_number is not None:
            chunk["page_number"] = page_number
        chunks.append(chunk)

    logger.info(
        "chunked_document",
        source_doc=source_doc,
        total_chunks=len(chunks),
        total_tokens=_count_tokens(text),
    )
    return chunks
