"""DeBERTa-based objection classifier for opposing counsel.

Uses a fine-tuned 7-class sequence classifier on GPU (~350MB VRAM) to decide
whether a user's question violates the Federal Rules of Evidence. Falls back
to the zero-shot NLI pipeline if the fine-tuned model is not found.

Inference targets ~5-10ms per call on GPU, <50ms on CPU fallback.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import structlog
from transformers import pipeline

from src.classifier.config import (
    CLASSIFIER_DEVICE,
    CLASSIFIER_FALLBACK_MODEL,
    CLASSIFIER_MODEL,
    OBJECTION_THRESHOLD,
    OBJECTION_THRESHOLDS,
)

logger = structlog.get_logger()

# Short objection type → FRE rule number (mirrors rules-of-evidence MCP)
OBJECTION_RULES: dict[str, str] = {
    "hearsay": "802",
    "leading": "611(c)",
    "irrelevant": "401",
    "speculation": "602",
    "compound": "611(a)",
    "asked_and_answered": "611(a)",
}

# Zero-shot fallback labels (only used when fine-tuned model is missing)
_ZS_LABELS: list[str] = [
    "hearsay",
    "leading",
    "irrelevant",
    "speculation",
    "compound",
    "asked and answered",
]
_ZS_LABEL_TO_TYPE: dict[str, str] = {
    "hearsay": "hearsay",
    "leading": "leading",
    "irrelevant": "irrelevant",
    "speculation": "speculation",
    "compound": "compound",
    "asked and answered": "asked_and_answered",
}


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
    """DeBERTa classifier for detecting objectionable questions.

    Prefers the fine-tuned text-classification model at the configured path.
    Falls back to zero-shot NLI pipeline if the fine-tuned model is missing.

    Args:
        model_name: Model path or HuggingFace ID. Defaults to config value.
        device: Torch device string. Defaults to "cuda".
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
        self._is_zero_shot = False

        logger.info(
            "objection_classifier_loading",
            model=model_name,
            device=device,
            threshold=threshold,
        )
        load_start = time.perf_counter()

        # Try fine-tuned model first, fall back to zero-shot
        model_path = Path(model_name)
        if model_path.is_dir() and (model_path / "config.json").exists():
            self._pipe = pipeline(
                "text-classification",
                model=str(model_path),
                device=device,
            )
            logger.info("objection_classifier_mode", mode="fine-tuned")
        else:
            logger.warning(
                "objection_classifier_fallback",
                reason=f"Fine-tuned model not found at {model_name}",
                fallback=CLASSIFIER_FALLBACK_MODEL,
            )
            self._pipe = pipeline(
                "zero-shot-classification",
                model=CLASSIFIER_FALLBACK_MODEL,
                device=device,
            )
            self._is_zero_shot = True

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

        if self._is_zero_shot:
            result = self._pipe(
                text,
                candidate_labels=_ZS_LABELS,
                hypothesis_template="This question is objectionable because it is {}.",
                multi_label=True,
            )
            top_label = result["labels"][0]
            top_score = result["scores"][0]
            objection_type = _ZS_LABEL_TO_TYPE.get(top_label, top_label)
        else:
            result = self._pipe(text)[0]
            objection_type = result["label"]
            top_score = result["score"]

        elapsed_ms = (time.perf_counter() - start) * 1000

        # "none" predictions never trigger objections regardless of score
        if objection_type == "none":
            should_object = False
        else:
            # Per-class threshold (weaker classes need higher confidence)
            class_threshold = OBJECTION_THRESHOLDS.get(objection_type, self._threshold)
            should_object = top_score >= class_threshold

        logger.info(
            "objection_classified",
            question=question[:80],
            top_label=objection_type,
            confidence=round(top_score, 4),
            should_object=should_object,
            elapsed_ms=round(elapsed_ms, 1),
        )

        return ObjectionResult(
            should_object=should_object,
            objection_type=objection_type,
            confidence=top_score,
            rule_number=OBJECTION_RULES.get(objection_type, "611(a)"),
        )
