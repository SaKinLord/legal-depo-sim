"""Weaviate vector store wrapper for document chunk storage and retrieval.

Connects to a local Weaviate instance on port 8090. Embeddings are
provided externally (all-MiniLM-L6-v2 on CPU) — no Weaviate vectorizer
modules are used.
"""

from __future__ import annotations

import asyncio

import structlog
import weaviate
from weaviate.classes.config import Configure, DataType, Property
from weaviate.classes.query import Filter, MetadataQuery

from src.graph.state import DocChunk

logger = structlog.get_logger()

_DEFAULT_HOST = "localhost"
_DEFAULT_HTTP_PORT = 8090
_DEFAULT_GRPC_PORT = 50051


class VectorStore:
    """Async wrapper around the Weaviate v4 Python client.

    All public methods are async. Sync Weaviate calls are offloaded
    to a thread pool via asyncio.to_thread so the event loop stays
    unblocked.
    """

    def __init__(
        self,
        *,
        host: str = _DEFAULT_HOST,
        http_port: int = _DEFAULT_HTTP_PORT,
        grpc_port: int = _DEFAULT_GRPC_PORT,
    ) -> None:
        self._host = host
        self._http_port = http_port
        self._grpc_port = grpc_port
        self._client: weaviate.WeaviateClient | None = None

    async def connect(self) -> None:
        """Connect to the local Weaviate instance."""
        self._client = await asyncio.to_thread(
            weaviate.connect_to_local,
            host=self._host,
            port=self._http_port,
            grpc_port=self._grpc_port,
            skip_init_checks=True,
        )
        logger.info(
            "weaviate_connected",
            host=self._host,
            http_port=self._http_port,
        )

    async def close(self) -> None:
        """Close the Weaviate client connection."""
        if self._client:
            await asyncio.to_thread(self._client.close)
            self._client = None
            logger.info("weaviate_disconnected")

    async def create_collection(self, name: str) -> None:
        """Create a collection with the document chunk schema.

        Uses no vectorizer module — embeddings are supplied at insert time.

        Args:
            name: Collection name (PascalCase by Weaviate convention).
        """
        assert self._client is not None, "Call connect() first"

        def _create() -> None:
            if self._client.collections.exists(name):
                logger.info("collection_exists", name=name)
                return
            self._client.collections.create(
                name=name,
                vectorizer_config=Configure.Vectorizer.none(),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="exhibit_id", data_type=DataType.TEXT),
                    Property(name="source_doc", data_type=DataType.TEXT),
                    Property(name="chunk_index", data_type=DataType.INT),
                    Property(name="page_number", data_type=DataType.INT),
                ],
            )
            logger.info("collection_created", name=name)

        await asyncio.to_thread(_create)

    async def insert_chunks(
        self,
        collection: str,
        chunks_with_embeddings: list[tuple[DocChunk, list[float]]],
    ) -> int:
        """Batch-insert document chunks with pre-computed embeddings.

        Args:
            collection: Target collection name.
            chunks_with_embeddings: List of (DocChunk, embedding) tuples.

        Returns:
            Number of objects inserted.
        """
        assert self._client is not None, "Call connect() first"

        def _insert() -> int:
            coll = self._client.collections.get(collection)
            with coll.batch.dynamic() as batch:
                for chunk, vector in chunks_with_embeddings:
                    batch.add_object(
                        properties={
                            "text": chunk["text"],
                            "exhibit_id": chunk.get("exhibit_id", ""),
                            "source_doc": chunk.get("source_doc", ""),
                            "chunk_index": chunk.get("chunk_index", 0),
                            "page_number": chunk.get("page_number", 0),
                        },
                        vector=vector,
                    )
            return len(chunks_with_embeddings)

        count = await asyncio.to_thread(_insert)
        logger.info("chunks_inserted", collection=collection, count=count)
        return count

    async def search(
        self,
        collection: str,
        query_embedding: list[float],
        *,
        top_k: int = 2,
    ) -> list[DocChunk]:
        """Retrieve the most relevant chunks via vector similarity.

        Args:
            collection: Collection to search.
            query_embedding: Query vector (384-dim from all-MiniLM-L6-v2).
            top_k: Number of results to return (default 2 per spec).

        Returns:
            List of DocChunk dicts ordered by relevance (highest first).
        """
        assert self._client is not None, "Call connect() first"

        def _search() -> list[DocChunk]:
            coll = self._client.collections.get(collection)
            response = coll.query.near_vector(
                near_vector=query_embedding,
                limit=top_k,
                return_metadata=MetadataQuery(distance=True),
            )
            results: list[DocChunk] = []
            for obj in response.objects:
                props = obj.properties
                distance = obj.metadata.distance or 0.0
                relevance = round(1.0 - distance, 4)
                chunk: DocChunk = {
                    "exhibit_id": props.get("exhibit_id", ""),
                    "text": props.get("text", ""),
                    "relevance_score": relevance,
                    "source_doc": props.get("source_doc", ""),
                    "chunk_index": props.get("chunk_index", 0),
                }
                page = props.get("page_number")
                if page:
                    chunk["page_number"] = page
                results.append(chunk)
            return results

        results = await asyncio.to_thread(_search)
        logger.info(
            "vector_search",
            collection=collection,
            top_k=top_k,
            results=len(results),
        )
        return results

    async def get_by_source_doc(
        self,
        collection: str,
        source_doc: str,
    ) -> list[DocChunk]:
        """Retrieve all chunks for a specific source document.

        Args:
            collection: Collection to query.
            source_doc: Source document identifier to filter by.

        Returns:
            List of DocChunk dicts ordered by chunk_index.
        """
        assert self._client is not None, "Call connect() first"

        def _fetch() -> list[DocChunk]:
            coll = self._client.collections.get(collection)
            response = coll.query.fetch_objects(
                filters=Filter.by_property("source_doc").equal(source_doc),
                limit=500,
            )
            chunks: list[DocChunk] = []
            for obj in response.objects:
                props = obj.properties
                chunk: DocChunk = {
                    "exhibit_id": props.get("exhibit_id", ""),
                    "text": props.get("text", ""),
                    "relevance_score": 0.0,
                    "source_doc": props.get("source_doc", ""),
                    "chunk_index": props.get("chunk_index", 0),
                }
                page = props.get("page_number")
                if page:
                    chunk["page_number"] = page
                chunks.append(chunk)
            chunks.sort(key=lambda c: c.get("chunk_index", 0))
            return chunks

        return await asyncio.to_thread(_fetch)

    async def list_source_docs(self, collection: str) -> list[str]:
        """List distinct source document names in a collection.

        Args:
            collection: Collection to query.

        Returns:
            Sorted list of unique source_doc values.
        """
        assert self._client is not None, "Call connect() first"

        def _list() -> list[str]:
            coll = self._client.collections.get(collection)
            response = coll.query.fetch_objects(limit=500)
            names: set[str] = set()
            for obj in response.objects:
                name = obj.properties.get("source_doc", "")
                if name:
                    names.add(name)
            return sorted(names)

        return await asyncio.to_thread(_list)
