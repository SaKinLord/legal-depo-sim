"""Phase 2 tests — RAG pipeline, MCP servers, document retrieval.

Every test uses mocks — no running Weaviate, no real embeddings,
no llama-server or GPU required.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from langchain_core.messages import AIMessage


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------


class TestChunker:
    """Tests for the document chunking pipeline."""

    def test_chunker_under_250_tokens(self):
        """chunk_document produces chunks under 250 tokens."""
        from src.rag.chunker import chunk_document

        # Build text exceeding 250 tokens to force multiple chunks
        long_text = " ".join(
            f"Sentence number {i} has plenty of words to fill the chunk."
            for i in range(80)
        )
        metadata = {"source_doc": "test.pdf", "exhibit_id": "EX-001"}
        chunks = chunk_document(long_text, metadata)

        assert len(chunks) > 1
        for chunk in chunks:
            token_count = len(chunk["text"].split())
            assert token_count <= 250, (
                f"Chunk has {token_count} tokens, exceeds 250 limit"
            )

    def test_chunker_overlap(self):
        """Consecutive chunks share a 1-sentence overlap."""
        from src.rag.chunker import _split_sentences, chunk_document

        sentences = [
            f"Unique sentence number {i} about topic area {i} ends here."
            for i in range(60)
        ]
        text = " ".join(sentences)
        metadata = {"source_doc": "test.pdf"}
        chunks = chunk_document(text, metadata)

        assert len(chunks) >= 2, "Need at least 2 chunks for overlap test"

        for i in range(len(chunks) - 1):
            sents_current = _split_sentences(chunks[i]["text"])
            sents_next = _split_sentences(chunks[i + 1]["text"])
            assert sents_current[-1] == sents_next[0], (
                f"Chunk {i} last sentence should overlap with "
                f"chunk {i + 1} first sentence"
            )


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


class TestEmbedder:
    """Tests for the embedding pipeline."""

    def test_embedder_dimensions(self):
        """embed_query returns a 384-dimensional vector."""
        mock_model = MagicMock()
        mock_model.encode.return_value = np.zeros(384)

        with patch("src.rag.embedder._EMBEDDER", mock_model):
            from src.rag.embedder import embed_query

            result = embed_query("test query")
            assert len(result) == 384
            assert isinstance(result, list)

    def test_embedder_cpu(self):
        """Embedding model is loaded on CPU device."""
        import src.rag.embedder as emb_module

        original = emb_module._EMBEDDER
        try:
            emb_module._EMBEDDER = None
            with patch("src.rag.embedder.SentenceTransformer") as mock_st:
                mock_st.return_value = MagicMock()
                emb_module.get_embedder()
                mock_st.assert_called_once_with(
                    "all-MiniLM-L6-v2", device="cpu"
                )
        finally:
            emb_module._EMBEDDER = original


# ---------------------------------------------------------------------------
# VectorStore
# ---------------------------------------------------------------------------


class TestVectorStore:
    """Tests for the Weaviate vector store wrapper."""

    @pytest.mark.asyncio
    async def test_vector_store_schema(self):
        """VectorStore can create a collection with correct schema."""
        mock_client = MagicMock()
        mock_client.collections.exists.return_value = False

        with patch(
            "weaviate.connect_to_local", return_value=mock_client
        ):
            from src.rag.vector_store import VectorStore

            store = VectorStore()
            await store.connect()
            await store.create_collection("TestCollection")

            mock_client.collections.create.assert_called_once()
            _, kwargs = mock_client.collections.create.call_args
            assert kwargs.get("name") == "TestCollection"


# ---------------------------------------------------------------------------
# RAG Graph Nodes
# ---------------------------------------------------------------------------


class TestRetrieveContext:
    """Tests for the retrieve_context graph node."""

    @pytest.mark.asyncio
    async def test_retrieve_context_populates_rag_chunks(self):
        """retrieve_context node populates rag_chunks from vector store."""
        mock_chunks = [
            {
                "exhibit_id": "EX-001",
                "text": "Supply agreement terms and conditions.",
                "relevance_score": 0.92,
                "source_doc": "contract.pdf",
                "chunk_index": 0,
            },
        ]

        mock_store = AsyncMock()
        mock_store.search = AsyncMock(return_value=mock_chunks)

        with (
            patch(
                "src.graph.nodes._get_vector_store",
                AsyncMock(return_value=mock_store),
            ),
            patch(
                "src.graph.nodes.embed_query",
                return_value=[0.1] * 384,
            ),
        ):
            from src.graph.nodes import retrieve_context

            state = {
                "transcript": [
                    {
                        "speaker": "user",
                        "text": "What was in the contract?",
                    },
                ],
                "rag_chunks": [],
            }
            result = await retrieve_context(state)
            assert result["rag_chunks"] == mock_chunks
            mock_store.search.assert_called_once()


class TestWitnessRAG:
    """Tests for witness_respond RAG integration."""

    @pytest.mark.asyncio
    async def test_witness_rag_format(self, mock_llm):
        """witness_respond includes exhibit citations when rag_chunks present."""
        from src.graph.nodes import witness_respond

        state = {
            "transcript": [
                {
                    "speaker": "user",
                    "text": "What was the delivery schedule?",
                },
            ],
            "rag_chunks": [
                {
                    "exhibit_id": "EX-001",
                    "text": "Deliveries were scheduled quarterly.",
                    "relevance_score": 0.9,
                    "source_doc": "contract.pdf",
                },
            ],
            "turn_count": 0,
        }
        result = await witness_respond(state)

        assert result["cited_exhibits"] == ["EX-001"]
        assert result["transcript"][0]["docs_cited"] == ["EX-001"]
        assert result["transcript"][0]["speaker"] == "witness"

    @pytest.mark.asyncio
    async def test_witness_no_rag(self, mock_llm):
        """witness_respond works with empty rag_chunks (graceful degradation)."""
        from src.graph.nodes import witness_respond

        state = {
            "transcript": [
                {
                    "speaker": "user",
                    "text": "Were you at the meeting?",
                },
            ],
            "rag_chunks": [],
            "turn_count": 0,
        }
        result = await witness_respond(state)

        assert result["cited_exhibits"] == []
        assert result["transcript"][0]["speaker"] == "witness"
        assert result["transcript"][0]["text"] != ""

    def test_rag_token_limit(self):
        """RAG context is trimmed to 500 tokens max."""
        from src.graph.nodes import _format_rag_context

        # Create chunks that together exceed 500 tokens
        long_text = " ".join(["word"] * 400)
        chunks = [
            {
                "exhibit_id": "EX-001",
                "text": long_text,
                "source_doc": "a.pdf",
            },
            {
                "exhibit_id": "EX-002",
                "text": long_text,
                "source_doc": "b.pdf",
            },
        ]
        result = _format_rag_context(chunks, max_tokens=500)

        token_count = len(result.split())
        assert token_count <= 500


# ---------------------------------------------------------------------------
# MCP Server: document-repo
# ---------------------------------------------------------------------------


class TestDocumentRepoMCP:
    """Tests for the document-repo MCP server tools."""

    @pytest.mark.asyncio
    async def test_document_repo_tools(self):
        """All 4 MCP tools are registered with correct schemas."""
        from src.mcp_servers.document_repo.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "search_documents",
            "get_document",
            "list_documents",
            "ingest_document",
        }

        schemas = {t.name: t.inputSchema for t in tools}
        assert "query" in schemas["search_documents"]["properties"]
        assert "doc_id" in schemas["get_document"]["properties"]
        assert "text" in schemas["ingest_document"]["properties"]


# ---------------------------------------------------------------------------
# MCP Server: rules-of-evidence
# ---------------------------------------------------------------------------


class TestRulesOfEvidenceMCP:
    """Tests for the rules-of-evidence MCP server tools."""

    @pytest.mark.asyncio
    async def test_rules_of_evidence_tools(self):
        """All 3 MCP tools are registered with correct names."""
        from src.mcp_servers.rules_of_evidence.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "lookup_rule",
            "search_rules",
            "get_objection_basis",
        }

    @pytest.mark.asyncio
    async def test_rules_lookup(self):
        """lookup_rule returns correct rule for known rule numbers."""
        from src.mcp_servers.rules_of_evidence.server import call_tool

        result = await call_tool("lookup_rule", {"rule_number": "802"})
        data = json.loads(result[0].text)
        assert data["rule_number"] == "802"
        assert "Hearsay" in data["title"]

    @pytest.mark.asyncio
    async def test_objection_basis(self):
        """get_objection_basis maps objection types to correct FRE rules."""
        from src.mcp_servers.rules_of_evidence.server import call_tool

        mappings = {
            "hearsay": "802",
            "relevance": "401",
            "leading": "611(c)",
            "speculation": "602",
        }
        for obj_type, expected_rule in mappings.items():
            result = await call_tool(
                "get_objection_basis",
                {"objection_type": obj_type},
            )
            data = json.loads(result[0].text)
            assert data["rule_number"] == expected_rule, (
                f"{obj_type} should map to {expected_rule}"
            )


# ---------------------------------------------------------------------------
# MCP Server: persona-config
# ---------------------------------------------------------------------------


class TestPersonaConfigMCP:
    """Tests for the persona-config MCP server tools."""

    @pytest.mark.asyncio
    async def test_persona_config_tools(self):
        """All 3 MCP tools are registered with correct names."""
        from src.mcp_servers.persona_config.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "load_persona",
            "update_state",
            "get_knowledge_boundary",
        }

    @pytest.mark.asyncio
    async def test_load_persona(self):
        """load_persona returns correct persona definition for known IDs."""
        from src.mcp_servers.persona_config.server import call_tool

        result = await call_tool(
            "load_persona", {"persona_id": "hostile_cfo"}
        )
        data = json.loads(result[0].text)
        assert data["name"] == "Robert Harrington"
        assert data["demeanor"] == "hostile"
        assert "knowledge_boundary" in data

    @pytest.mark.asyncio
    async def test_knowledge_boundary(self):
        """get_knowledge_boundary returns knows/doesn't_know/won't_answer."""
        from src.mcp_servers.persona_config.server import call_tool

        result = await call_tool(
            "get_knowledge_boundary",
            {"persona_id": "cooperative_engineer"},
        )
        data = json.loads(result[0].text)
        assert "knows_about" in data
        assert "does_not_know" in data
        assert "will_not_answer" in data
        assert data["name"] == "Sarah Chen"

    @pytest.mark.asyncio
    async def test_unknown_persona_returns_error(self):
        """load_persona returns error for unknown persona IDs."""
        from src.mcp_servers.persona_config.server import call_tool

        result = await call_tool(
            "load_persona", {"persona_id": "nonexistent"}
        )
        data = json.loads(result[0].text)
        assert "error" in data
        assert data["code"] == "NOT_FOUND"


# ---------------------------------------------------------------------------
# MCP Server: scoring-rubric
# ---------------------------------------------------------------------------


class TestScoringRubricMCP:
    """Tests for the scoring-rubric MCP server tools."""

    @pytest.mark.asyncio
    async def test_scoring_rubric_tools(self):
        """All 3 MCP tools are registered with correct names."""
        from src.mcp_servers.scoring_rubric.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "get_rubric",
            "compute_score",
            "generate_feedback",
        }

    @pytest.mark.asyncio
    async def test_get_rubric(self):
        """get_rubric returns rubric with four scored dimensions."""
        from src.mcp_servers.scoring_rubric.server import call_tool

        result = await call_tool(
            "get_rubric", {"practice_area": "litigation"}
        )
        data = json.loads(result[0].text)
        assert "dimensions" in data
        dims = data["dimensions"]
        assert set(dims.keys()) == {
            "question_clarity",
            "evidence_extraction",
            "objection_handling",
            "witness_control",
        }
        # Weights must sum to 1.0
        total_weight = sum(d["weight"] for d in dims.values())
        assert abs(total_weight - 1.0) < 0.01

    @pytest.mark.asyncio
    async def test_compute_score(self):
        """compute_score calculates weighted overall score correctly."""
        from src.mcp_servers.scoring_rubric.server import call_tool

        raw_scores = {
            "question_clarity": 8.0,
            "evidence_extraction": 6.0,
            "objection_handling": 7.0,
            "witness_control": 5.0,
        }
        result = await call_tool(
            "compute_score",
            {"practice_area": "litigation", "raw_scores": raw_scores},
        )
        data = json.loads(result[0].text)
        # 8*0.25 + 6*0.30 + 7*0.20 + 5*0.25 = 6.45
        assert abs(data["overall"] - 6.45) < 0.01


# ---------------------------------------------------------------------------
# MCP Server: transcript-store
# ---------------------------------------------------------------------------


class TestTranscriptStoreMCP:
    """Tests for the transcript-store MCP server tools."""

    @pytest.mark.asyncio
    async def test_transcript_store_tools(self):
        """All 3 MCP tools are registered with correct names."""
        from src.mcp_servers.transcript_store.server import list_tools

        tools = await list_tools()
        tool_names = {t.name for t in tools}
        assert tool_names == {
            "save_transcript",
            "get_history",
            "get_progress_trend",
        }

    @pytest.mark.asyncio
    async def test_save_and_retrieve(self):
        """save_transcript persists data and get_history retrieves it."""
        from src.mcp_servers.transcript_store.server import (
            _transcripts,
            call_tool,
        )

        _transcripts.clear()

        save_result = await call_tool(
            "save_transcript",
            {
                "session_id": "test-001",
                "user_id": "user-a",
                "transcript": [
                    {
                        "speaker": "user",
                        "text": "Q1",
                        "timestamp": "2026-01-01T00:00:00Z",
                    },
                    {
                        "speaker": "witness",
                        "text": "A1",
                        "timestamp": "2026-01-01T00:00:01Z",
                    },
                ],
                "scores": {"overall": 7.5},
            },
        )
        save_data = json.loads(save_result[0].text)
        assert save_data["status"] == "ok"
        assert save_data["turn_count"] == 1

        history_result = await call_tool(
            "get_history", {"user_id": "user-a"}
        )
        history_data = json.loads(history_result[0].text)
        assert len(history_data["sessions"]) == 1
        assert history_data["sessions"][0]["session_id"] == "test-001"

        _transcripts.clear()

    @pytest.mark.asyncio
    async def test_progress_trend_no_data(self):
        """get_progress_trend returns insufficient_data for unknown user."""
        from src.mcp_servers.transcript_store.server import (
            _transcripts,
            call_tool,
        )

        _transcripts.clear()

        result = await call_tool(
            "get_progress_trend", {"user_id": "unknown-user"}
        )
        data = json.loads(result[0].text)
        assert data["session_count"] == 0
        assert data["trend"] == "insufficient_data"
