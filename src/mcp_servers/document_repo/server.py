"""document-repo MCP server — semantic search over case documents.

Exposes four tools for the LangGraph agents:
  - search_documents: vector similarity search (primary tool)
  - get_document: retrieve full document by source_doc ID
  - list_documents: list available documents
  - ingest_document: chunk, embed, and store a new document

The graph calls these tools deterministically — the 4B LLM never
decides when to search. Embeddings run on CPU only.
"""

from __future__ import annotations

import asyncio
import json

import structlog
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from src.mcp_servers.document_repo.config import (
    COLLECTION_NAME,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_HOST,
    WEAVIATE_HTTP_PORT,
)
from src.rag.chunker import chunk_document
from src.rag.embedder import embed_chunks, embed_query, get_embedder
from src.rag.vector_store import VectorStore

logger = structlog.get_logger()

app = Server("document-repo")

# Shared VectorStore instance — lazily initialised on first tool call
_store: VectorStore | None = None
_store_lock = asyncio.Lock()


async def _get_store() -> VectorStore:
    """Return the shared VectorStore, connecting on first use."""
    global _store
    async with _store_lock:
        if _store is None:
            _store = VectorStore(
                host=WEAVIATE_HOST,
                http_port=WEAVIATE_HTTP_PORT,
                grpc_port=WEAVIATE_GRPC_PORT,
            )
            await _store.connect()
            await _store.create_collection(COLLECTION_NAME)
    return _store


# ------------------------------------------------------------------
# Tool definitions
# ------------------------------------------------------------------


@app.list_tools()
async def list_tools() -> list[Tool]:
    """Register available tools with their JSON Schema inputs."""
    return [
        Tool(
            name="search_documents",
            description=(
                "Semantic search over case documents. Returns top-k "
                "chunks with text, source_doc, chunk_index, and "
                "relevance_score."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language search query",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results (default 2)",
                        "default": 2,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="get_document",
            description="Retrieve full document text by source document ID.",
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "Source document identifier",
                    },
                },
                "required": ["doc_id"],
            },
        ),
        Tool(
            name="list_documents",
            description="List all available document names in the store.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="ingest_document",
            description=(
                "Ingest a document: chunk, embed, and store in the "
                "vector database. Returns chunk count."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Full document text",
                    },
                    "metadata": {
                        "type": "object",
                        "description": ("Document metadata — must include source_doc"),
                        "properties": {
                            "source_doc": {"type": "string"},
                            "exhibit_id": {"type": "string"},
                            "page_number": {"type": "integer"},
                        },
                        "required": ["source_doc"],
                    },
                },
                "required": ["text", "metadata"],
            },
        ),
    ]


# ------------------------------------------------------------------
# Tool dispatch
# ------------------------------------------------------------------


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Route incoming tool calls to the appropriate handler."""
    handlers = {
        "search_documents": _handle_search,
        "get_document": _handle_get_document,
        "list_documents": _handle_list_documents,
        "ingest_document": _handle_ingest,
    }
    handler = handlers.get(name)
    if handler is None:
        return [_error(f"Unknown tool: {name}", "UNKNOWN_TOOL")]
    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("tool_error", tool=name)
        return [_error(str(exc), "INTERNAL_ERROR")]


# ------------------------------------------------------------------
# Handlers
# ------------------------------------------------------------------


async def _handle_search(args: dict) -> list[TextContent]:
    """Embed query → vector search → return top-k chunks."""
    store = await _get_store()
    query = args["query"]
    top_k = args.get("top_k", 2)

    query_vec = await asyncio.to_thread(embed_query, query)
    results = await store.search(COLLECTION_NAME, query_vec, top_k=top_k)

    response = [
        {
            "chunk_text": r["text"],
            "source_doc": r.get("source_doc", ""),
            "chunk_index": r.get("chunk_index", 0),
            "relevance_score": r.get("relevance_score", 0.0),
        }
        for r in results
    ]
    logger.info(
        "search_documents",
        query=query[:80],
        top_k=top_k,
        results=len(response),
    )
    return [TextContent(type="text", text=json.dumps(response))]


async def _handle_get_document(args: dict) -> list[TextContent]:
    """Fetch all chunks for a source_doc, concatenate into full text."""
    store = await _get_store()
    doc_id = args["doc_id"]

    chunks = await store.get_by_source_doc(COLLECTION_NAME, doc_id)

    if not chunks:
        return [_error(f"Document not found: {doc_id}", "NOT_FOUND")]

    full_text = "\n\n".join(c["text"] for c in chunks)
    response = {
        "doc_id": doc_id,
        "text": full_text,
        "chunk_count": len(chunks),
    }
    logger.info("get_document", doc_id=doc_id, chunks=len(chunks))
    return [TextContent(type="text", text=json.dumps(response))]


async def _handle_list_documents(args: dict) -> list[TextContent]:
    """Return sorted list of distinct source_doc names."""
    store = await _get_store()

    docs = await store.list_source_docs(COLLECTION_NAME)

    response = {"documents": docs, "count": len(docs)}
    logger.info("list_documents", count=len(docs))
    return [TextContent(type="text", text=json.dumps(response))]


async def _handle_ingest(args: dict) -> list[TextContent]:
    """Chunk → embed → insert a new document into Weaviate."""
    store = await _get_store()
    text = args["text"]
    metadata = args["metadata"]

    chunks = await asyncio.to_thread(chunk_document, text, metadata)
    embedded = await asyncio.to_thread(embed_chunks, chunks)
    count = await store.insert_chunks(COLLECTION_NAME, embedded)

    response = {
        "source_doc": metadata.get("source_doc", "unknown"),
        "chunks_created": count,
        "status": "ok",
    }
    logger.info(
        "ingest_document",
        source_doc=response["source_doc"],
        chunks=count,
    )
    return [TextContent(type="text", text=json.dumps(response))]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _error(message: str, code: str) -> TextContent:
    """Build a structured error response."""
    return TextContent(
        type="text",
        text=json.dumps({"error": message, "code": code}),
    )


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------


async def main() -> None:
    """Run the document-repo MCP server via stdio transport."""
    get_embedder()  # pre-load embedding model at startup
    logger.info("document_repo_server_starting")

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
