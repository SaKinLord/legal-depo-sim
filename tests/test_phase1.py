"""Phase 1 tests — graph, state, LLM presets, API endpoints.

Every test uses the mock_llm fixture from conftest.py.
No running llama-server or GPU is required.
"""

from __future__ import annotations

import pytest

from src.graph.deposition_graph import build_deposition_graph
from src.graph.edges import has_objection, session_complete
from src.graph.state import DepositionState
from src.llm.config import get_counsel_llm, get_mentor_llm, get_witness_llm


# ---------------------------------------------------------------------------
# Graph & State
# ---------------------------------------------------------------------------


class TestGraph:
    """Tests for the LangGraph skeleton."""

    def test_graph_compiles(self):
        """build_deposition_graph returns a compiled graph with all nodes."""
        graph = build_deposition_graph()
        node_names = set(graph.nodes.keys()) - {"__start__"}
        expected = {
            "setup",
            "start",
            "user_input",
            "retrieve_context",
            "objection_check",
            "witness",
            "consistency_check",
            "update",
            "mentor",
            "save",
        }
        assert node_names == expected

    def test_graph_compiles_with_checkpointer(self):
        """Graph accepts optional checkpointer and interrupt_before."""
        from langgraph.checkpoint.memory import MemorySaver

        graph = build_deposition_graph(
            checkpointer=MemorySaver(),
            interrupt_before=["user_input"],
        )
        assert graph is not None


class TestState:
    """Tests for the DepositionState schema."""

    def test_state_creation(self, sample_state):
        """DepositionState can be instantiated with required fields."""
        state: DepositionState = sample_state
        assert state["session_id"] == "test-session-001"
        assert state["difficulty"] == "junior"
        assert state["max_turns"] == 5
        assert state["transcript"] == []

    def test_state_supports_transcript_append(self, sample_state):
        """Transcript list supports appending entries."""
        state: DepositionState = sample_state
        state["transcript"].append(
            {
                "speaker": "user",
                "text": "Were you at the meeting?",
                "timestamp": "2026-01-01T00:00:00+00:00",
            }
        )
        assert len(state["transcript"]) == 1
        assert state["transcript"][0]["speaker"] == "user"


class TestEdges:
    """Tests for conditional edge functions."""

    def test_has_objection_none(self, sample_state):
        """No objection pending routes to 'none'."""
        assert has_objection(sample_state) == "none"

    def test_has_objection_sustained(self, sample_state):
        """Sustained objection routes to 'sustained'."""
        sample_state["is_objection_pending"] = True
        sample_state["objection_ruling"] = "sustained"
        assert has_objection(sample_state) == "sustained"

    def test_has_objection_overruled(self, sample_state):
        """Overruled objection routes to 'overruled'."""
        sample_state["is_objection_pending"] = True
        sample_state["objection_ruling"] = "overruled"
        assert has_objection(sample_state) == "overruled"

    def test_session_complete_continue(self, sample_state):
        """Session continues when turn_count < max_turns."""
        sample_state["turn_count"] = 2
        sample_state["max_turns"] = 5
        assert session_complete(sample_state) == "continue"

    def test_session_complete_max_turns(self, sample_state):
        """Session completes when turn_count reaches max_turns."""
        sample_state["turn_count"] = 5
        sample_state["max_turns"] = 5
        assert session_complete(sample_state) == "complete"

    def test_session_complete_status_complete(self, sample_state):
        """Session completes when status is explicitly set to complete."""
        sample_state["session_status"] = "complete"
        assert session_complete(sample_state) == "complete"

    def test_session_complete_status_error(self, sample_state):
        """Session completes when status is error."""
        sample_state["session_status"] = "error"
        assert session_complete(sample_state) == "complete"


# ---------------------------------------------------------------------------
# LLM Presets
# ---------------------------------------------------------------------------


class TestLLMPresets:
    """Tests for per-agent LLM preset configurations."""

    def test_witness_preset(self):
        """Witness LLM uses temperature=0.7, max_tokens=200."""
        llm = get_witness_llm()
        assert llm.temperature == 0.7
        assert llm.max_tokens == 200

    def test_counsel_preset(self):
        """Counsel LLM uses temperature=0.2, max_tokens=60."""
        llm = get_counsel_llm()
        assert llm.temperature == 0.2
        assert llm.max_tokens == 60

    def test_mentor_preset(self):
        """Mentor LLM uses temperature=0.3, max_tokens=512."""
        llm = get_mentor_llm()
        assert llm.temperature == 0.3
        assert llm.max_tokens == 512

    def test_presets_use_env_vars(self):
        """All presets read model name from LLM_MODEL env var."""
        llm = get_witness_llm()
        assert llm.model_name == "test-model"


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Tests for GET /health."""

    @pytest.mark.asyncio
    async def test_health_returns_ok(self, async_client):
        """Health endpoint returns 200 with status ok."""
        resp = await async_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "model" in data
        assert "llm_base_url" in data


class TestSessionLifecycle:
    """Tests for the full session start → turn → status → end flow."""

    @pytest.mark.asyncio
    async def test_full_lifecycle(self, async_client):
        """Start session, run a turn, check status, end session."""
        # Start
        resp = await async_client.post(
            "/session/start",
            json={"case_id": "test-case", "max_turns": 5},
        )
        assert resp.status_code == 201
        start_data = resp.json()
        session_id = start_data["session_id"]
        assert start_data["greeting"] != ""

        # Turn
        resp = await async_client.post(
            f"/session/{session_id}/turn",
            json={"user_text": "Were you at the meeting on March 5th?"},
        )
        assert resp.status_code == 200
        turn_data = resp.json()
        assert turn_data["witness_response"] != ""
        assert turn_data["turn_count"] == 1
        assert turn_data["session_status"] == "active"

        # Status
        resp = await async_client.get(f"/session/{session_id}/status")
        assert resp.status_code == 200
        status_data = resp.json()
        assert status_data["turn_count"] == 1
        assert status_data["status"] == "active"

        # End
        resp = await async_client.post(f"/session/{session_id}/end")
        assert resp.status_code == 200
        end_data = resp.json()
        assert end_data["scores"] is not None
        assert end_data["mentor_feedback"] is not None
        assert end_data["total_turns"] == 1

    @pytest.mark.asyncio
    async def test_session_conflict_returns_409(self, async_client):
        """Starting a second session while one is active returns 409."""
        # Start first session
        resp1 = await async_client.post(
            "/session/start",
            json={},
        )
        assert resp1.status_code == 201

        # Attempt second session
        resp2 = await async_client.post(
            "/session/start",
            json={},
        )
        assert resp2.status_code == 409
        assert "detail" in resp2.json()

        # Clean up — end the first session
        session_id = resp1.json()["session_id"]
        await async_client.post(f"/session/{session_id}/end")

    @pytest.mark.asyncio
    async def test_invalid_session_returns_404(self, async_client):
        """Accessing a non-existent session returns 404."""
        resp = await async_client.get("/session/nonexistent-id/status")
        assert resp.status_code == 404
        assert "detail" in resp.json()

    @pytest.mark.asyncio
    async def test_turn_after_end_returns_404(self, async_client):
        """Submitting a turn after session ends returns 404."""
        # Start and immediately end
        resp = await async_client.post(
            "/session/start",
            json={"max_turns": 5},
        )
        session_id = resp.json()["session_id"]
        await async_client.post(f"/session/{session_id}/end")

        # Try a turn on the ended session
        resp = await async_client.post(
            f"/session/{session_id}/turn",
            json={"user_text": "Any question"},
        )
        assert resp.status_code == 404
