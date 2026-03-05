"""Configuration for the rules-of-evidence MCP server.

All settings are read from environment variables with sensible defaults
for local development.
"""

from __future__ import annotations

import os

EMBEDDING_DEVICE: str = os.environ.get("EMBEDDING_DEVICE", "cpu")
SERVER_PORT: int = int(os.environ.get("RULES_SERVER_PORT", "8101"))
