"""Evidently AI monitoring configuration.

Reports are saved locally — no dashboard server required.
"""

from __future__ import annotations

import os

# Directory for Evidently HTML reports
REPORTS_DIR: str = os.environ.get("EVIDENTLY_REPORTS_DIR", "ml/reports")

# Reference dataset for drift comparison (created after enough sessions)
REFERENCE_DATA_PATH: str = os.environ.get(
    "EVIDENTLY_REFERENCE_DATA", "ml/data/reference_sessions.json"
)

# Statistical drift detection threshold (lower = more sensitive)
DRIFT_THRESHOLD: float = float(
    os.environ.get("EVIDENTLY_DRIFT_THRESHOLD", "0.05")
)
