"""Configuration for the document-repo MCP server.

All settings are read from environment variables with sensible defaults
for local development.
"""

from __future__ import annotations

import os

WEAVIATE_HOST: str = os.environ.get("WEAVIATE_HOST", "localhost")
WEAVIATE_HTTP_PORT: int = int(os.environ.get("WEAVIATE_HTTP_PORT", "8090"))
WEAVIATE_GRPC_PORT: int = int(os.environ.get("WEAVIATE_GRPC_PORT", "50051"))

COLLECTION_NAME: str = os.environ.get(
    "DOCUMENT_COLLECTION", "DepositionDocuments"
)

EMBEDDING_DEVICE: str = os.environ.get("EMBEDDING_DEVICE", "cpu")
