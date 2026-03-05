"""MLOps configuration loaded from environment variables.

All paths are relative to the project root. MLflow uses a local file store
so no MLflow server process is required.
"""

from __future__ import annotations

import os

# MLflow tracking URI — local file store, no server needed
MLFLOW_TRACKING_URI: str = os.environ.get(
    "MLFLOW_TRACKING_URI", "file:./ml/mlruns"
)

# Default experiment name for all deposition sessions
EXPERIMENT_NAME: str = os.environ.get(
    "MLFLOW_EXPERIMENT_NAME", "legal-depo-sim"
)

# Whether to log artifacts (transcripts, configs) alongside metrics
LOG_ARTIFACTS: bool = os.environ.get(
    "MLFLOW_LOG_ARTIFACTS", "true"
).lower() in ("true", "1", "yes")
