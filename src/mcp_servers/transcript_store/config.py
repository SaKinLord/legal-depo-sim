"""Configuration for the transcript-store MCP server.

All settings are read from environment variables with sensible defaults
for local development.
"""

from __future__ import annotations

import os

SERVER_PORT: int = int(os.environ.get("TRANSCRIPT_SERVER_PORT", "8104"))
