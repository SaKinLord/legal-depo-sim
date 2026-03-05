"""Guardrails configuration loaded from environment variables.

Guardrails are enabled by default. Set env vars to "false" to disable.
"""

from __future__ import annotations

import os

# PII scrubbing — runs on all input before LLM and on all output after LLM
ENABLE_PII_SCRUB: bool = os.environ.get("ENABLE_PII_SCRUB", "true").lower() in (
    "true",
    "1",
    "yes",
)

# Content filter — blocks legal advice requests and inappropriate content
ENABLE_CONTENT_FILTER: bool = os.environ.get(
    "ENABLE_CONTENT_FILTER", "true"
).lower() in ("true", "1", "yes")

# Whether to log PII detection counts (never log the PII itself)
PII_LOG_DETECTIONS: bool = os.environ.get("PII_LOG_DETECTIONS", "false").lower() in (
    "true",
    "1",
    "yes",
)
