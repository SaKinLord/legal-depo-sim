"""Embedding-based consistency checker for witness statements.

Detects contradictions between the witness's current response and
all previous witness statements using cosine similarity on CPU.
The LLM NEVER judges contradictions — this is purely embedding-based.

Reuses the all-MiniLM-L6-v2 embedder from src.rag.embedder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import structlog

from src.rag.embedder import get_embedder

logger = structlog.get_logger()

_CONTRADICTION_THRESHOLD = 0.80


@dataclass(frozen=True, slots=True)
class ConsistencyResult:
    """Result from the consistency checker.

    Attributes:
        is_consistent: Whether the new statement is consistent.
        contradiction_score: Highest cosine similarity to a previous
            statement (0.0 if no previous statements).
        contradicted_statement: The most similar previous statement
            if flagged as inconsistent, else None.
    """

    is_consistent: bool
    contradiction_score: float
    contradicted_statement: str | None


class ConsistencyChecker:
    """Embedding-based contradiction detector for witness statements.

    Embeds the new statement and all previous witness statements, then
    checks for high-similarity pairs that may indicate contradictions.
    Runs on CPU only — reuses the already-loaded sentence-transformers
    embedder from the RAG pipeline.

    Args:
        threshold: Cosine similarity threshold above which two
            statements are flagged as potentially contradictory.
    """

    def __init__(
        self,
        threshold: float = _CONTRADICTION_THRESHOLD,
    ) -> None:
        self._threshold = threshold
        self._embedder = get_embedder()
        logger.info(
            "consistency_checker_init",
            threshold=threshold,
        )

    def check_consistency(
        self,
        new_statement: str,
        previous_statements: list[str],
    ) -> ConsistencyResult:
        """Check if a new witness statement contradicts previous ones.

        Embeds all statements and computes pairwise cosine similarity
        between the new statement and each previous one. High similarity
        (above threshold) suggests the witness is revisiting the same
        topic — which may indicate a contradiction if the content differs.

        Args:
            new_statement: The witness's latest response.
            previous_statements: All prior witness responses.

        Returns:
            ConsistencyResult with contradiction detection outcome.
        """
        if not previous_statements:
            return ConsistencyResult(
                is_consistent=True,
                contradiction_score=0.0,
                contradicted_statement=None,
            )

        start = time.perf_counter()

        # Embed all statements in a single batch
        all_texts = previous_statements + [new_statement]
        embeddings = self._embedder.encode(
            all_texts, show_progress_bar=False,
        )

        new_vec = embeddings[-1]
        prev_vecs = embeddings[:-1]

        # Cosine similarity between new and each previous
        new_norm = np.linalg.norm(new_vec)
        prev_norms = np.linalg.norm(prev_vecs, axis=1)
        denominators = np.maximum(new_norm * prev_norms, 1e-10)
        similarities = np.dot(prev_vecs, new_vec) / denominators

        max_idx = int(np.argmax(similarities))
        max_score = float(similarities[max_idx])

        elapsed_ms = (time.perf_counter() - start) * 1000

        is_inconsistent = max_score >= self._threshold
        contradicted = (
            previous_statements[max_idx] if is_inconsistent else None
        )

        logger.info(
            "consistency_checked",
            max_similarity=round(max_score, 4),
            is_consistent=not is_inconsistent,
            num_previous=len(previous_statements),
            elapsed_ms=round(elapsed_ms, 1),
        )

        return ConsistencyResult(
            is_consistent=not is_inconsistent,
            contradiction_score=max_score,
            contradicted_statement=contradicted,
        )
