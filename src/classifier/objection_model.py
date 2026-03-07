"""DeBERTa-based objection classifier for opposing counsel.

Runs zero-shot classification on GPU (fp16, ~350MB VRAM) to decide whether
a user's question violates the Federal Rules of Evidence. Inference targets
~5-10ms per call on GPU, <50ms on CPU fallback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import structlog
from transformers import pipeline

from src.classifier.config import (
    CLASSIFIER_DEVICE,
    CLASSIFIER_MODEL,
    OBJECTION_THRESHOLD,
)

logger = structlog.get_logger()


# Objection type → FRE rule number mapping (mirrors rules-of-evidence MCP)
OBJECTION_RULES: dict[str, str] = {
    "hearsay": "802",
    "leading": "611(c)",
    "relevance": "401",
    "speculation": "602",
    "foundation": "602",
    "compound": "611(a)",
    "argumentative": "611(a)",
    "asked_and_answered": "611(a)",
    "narrative": "611(a)",
    "assumes_facts": "611(a)",
    "best_evidence": "1002",
}

# Labels used for zero-shot classification
CANDIDATE_LABELS: list[str] = list(OBJECTION_RULES.keys())


@dataclass(frozen=True, slots=True)
class ObjectionResult:
    """Result from the objection classifier.

    Attributes:
        should_object: Whether the confidence exceeds the threshold.
        objection_type: Highest-scoring objection category.
        confidence: Model confidence for the top label (0.0 - 1.0).
        rule_number: Federal Rules of Evidence rule number.
    """

    should_object: bool
    objection_type: str
    confidence: float
    rule_number: str


class ObjectionClassifier:
    """Zero-shot DeBERTa classifier for detecting objectionable questions.

    The model is loaded once at init and reused across all calls.
    Runs on GPU by default (fp16, ~350MB VRAM). Falls back to CPU via env var.

    Args:
        model_name: HuggingFace model ID. Defaults to config value.
        device: Torch device string. Defaults to "cpu".
        threshold: Minimum confidence to trigger an objection.
    """

    def __init__(
        self,
        model_name: str = CLASSIFIER_MODEL,
        device: str = CLASSIFIER_DEVICE,
        threshold: float = OBJECTION_THRESHOLD,
    ) -> None:
        self._threshold = threshold
        self._device = device

        logger.info(
            "objection_classifier_loading",
            model=model_name,
            device=device,
            threshold=threshold,
        )
        load_start = time.perf_counter()

        self._pipe = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device,
        )

        load_ms = (time.perf_counter() - load_start) * 1000
        logger.info("objection_classifier_ready", load_ms=round(load_ms, 1))

    def classify(
        self,
        question: str,
        context: str = "",
    ) -> ObjectionResult:
        """Classify a user question for potential FRE violations.

        Args:
            question: The user's deposition question.
            context: Optional prior context (unused in v1, reserved for
                asked-and-answered detection in future versions).

        Returns:
            ObjectionResult with classification decision and metadata.
        """
        start = time.perf_counter()

        text = f"{context} {question}".strip() if context else question

        result = self._pipe(
            text,
            candidate_labels=CANDIDATE_LABELS,
            hypothesis_template="This question is objectionable because it is {}.",
            multi_label=True,
        )

        top_label: str = result["labels"][0]
        top_score: float = result["scores"][0]

        elapsed_ms = (time.perf_counter() - start) * 1000
        should_object = top_score >= self._threshold

        logger.info(
            "objection_classified",
            question=question[:80],
            top_label=top_label,
            confidence=round(top_score, 4),
            should_object=should_object,
            elapsed_ms=round(elapsed_ms, 1),
        )

        return ObjectionResult(
            should_object=should_object,
            objection_type=top_label,
            confidence=top_score,
            rule_number=OBJECTION_RULES.get(top_label, "611(a)"),
        )
