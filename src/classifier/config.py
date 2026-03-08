"""Configuration for the DeBERTa objection classifier.

All values are sourced from environment variables with sensible defaults.
The fine-tuned classifier runs on GPU (~350MB VRAM) alongside the Qwen 3.5-4B LLM.
Falls back to the zero-shot NLI model if the fine-tuned model is not found.
"""

from __future__ import annotations

import os


CLASSIFIER_MODEL: str = os.environ.get(
    "CLASSIFIER_MODEL", "ml/models/objection-classifier"
)

CLASSIFIER_DEVICE: str = os.environ.get("CLASSIFIER_DEVICE", "cuda")

OBJECTION_THRESHOLD: float = float(os.environ.get("OBJECTION_THRESHOLD", "0.65"))

# Zero-shot fallback model (used when fine-tuned model directory is missing)
CLASSIFIER_FALLBACK_MODEL: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
