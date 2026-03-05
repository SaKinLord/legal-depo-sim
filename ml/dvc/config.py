"""DVC data versioning configuration.

All paths are relative to the project root. Uses a local remote
for development — no cloud storage required.
"""

from __future__ import annotations

import os

# DVC remote type — "local" for local storage, no cloud
DVC_REMOTE: str = os.environ.get("DVC_REMOTE", "local")

# Directory for versioned training data
DATA_DIR: str = os.environ.get("DVC_DATA_DIR", "ml/data")

# Directory for versioned model artifacts (LoRA adapters, classifiers)
MODELS_DIR: str = os.environ.get("DVC_MODELS_DIR", "ml/models")

# Local DVC storage path (used when DVC_REMOTE=local)
DVC_STORAGE_DIR: str = os.environ.get("DVC_STORAGE_DIR", "ml/dvc-storage")
