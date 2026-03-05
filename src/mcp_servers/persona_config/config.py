"""Configuration for the persona-config MCP server.

All settings are read from environment variables with sensible defaults
for local development.
"""

from __future__ import annotations

import os

SERVER_PORT: int = int(os.environ.get("PERSONA_SERVER_PORT", "8102"))
PERSONAS_DIR: str = os.environ.get(
    "PERSONAS_DIR",
    os.path.join(os.path.dirname(__file__), "personas"),
)
