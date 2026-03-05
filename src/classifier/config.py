"""Configuration for the DeBERTa objection classifier.

All values are sourced from environment variables with sensible defaults.
The classifier runs on CPU only — GPU is reserved for the Qwen 3.5-0.8B LLM.
"""

from __future__ import annotations

import os


CLASSIFIER_MODEL: str = os.environ.get(
    "CLASSIFIER_MODEL", "microsoft/deberta-v3-base"
)

CLASSIFIER_DEVICE: str = os.environ.get("CLASSIFIER_DEVICE", "cpu")

OBJECTION_THRESHOLD: float = float(
    os.environ.get("OBJECTION_THRESHOLD", "0.7")
)
