"""Configuration for the scoring-rubric MCP server.

All settings are read from environment variables with sensible defaults
for local development.
"""

from __future__ import annotations

import os

SERVER_PORT: int = int(os.environ.get("SCORING_SERVER_PORT", "8103"))
