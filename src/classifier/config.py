"""Configuration for the DeBERTa objection classifier.

All values are sourced from environment variables with sensible defaults.
The classifier runs on GPU (fp16, ~350MB VRAM) alongside the Qwen 3.5-4B LLM.
"""

from __future__ import annotations

import os


CLASSIFIER_MODEL: str = os.environ.get(
    "CLASSIFIER_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
)

CLASSIFIER_DEVICE: str = os.environ.get("CLASSIFIER_DEVICE", "cuda")

OBJECTION_THRESHOLD: float = float(os.environ.get("OBJECTION_THRESHOLD", "0.65"))
