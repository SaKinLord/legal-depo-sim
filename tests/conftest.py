"""Shared pytest fixtures for the deposition simulator.

All fixtures ensure tests never hit a real llama-server.
The mock_llm fixture patches get_witness_llm (and get_llm) to return
a fake ChatOpenAI that produces canned witness responses.
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage


# ---------------------------------------------------------------------------
# Environment — prevent tests from ever reaching a real LLM server
# ---------------------------------------------------------------------------

os.environ.setdefault("LLM_BASE_URL", "http://fake-llm:9999/v1")
os.environ.setdefault("LLM_MODEL", "test-model")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_state() -> dict:
    """Return a minimal valid DepositionState for unit tests."""
    return {
        "session_id": "test-session-001",
        "case_id": "test-case-001",
        "persona_id": "hostile_cfo",
        "difficulty": "junior",
        "max_turns": 5,
        "turn_count": 0,
        "transcript": [],
        "cited_exhibits": [],
        "current_speaker": "witness",
        "is_objection_pending": False,
        "objection_ruling": None,
        "retrieved_docs": [],
        "rag_chunks": [],
        "consistency_flags": [],
        "mentor_feedback": None,
        "scores": None,
        "session_status": "active",
    }


@pytest.fixture()
def mock_llm():
    """Patch get_witness_llm so the witness node returns a canned response.

    Replaces the LLM with an AsyncMock that returns an AIMessage.
    Tests using this fixture never need a running llama-server.
    """
    fake_llm = AsyncMock()
    fake_llm.ainvoke.return_value = AIMessage(
        content="I don't recall the specifics of that matter."
    )

    with patch(
        "src.graph.nodes.get_witness_llm", return_value=fake_llm,
    ) as _mock:
        yield fake_llm


@pytest.fixture()
async def async_client(mock_llm):
    """Async HTTP client pointed at the FastAPI app.

    Uses httpx ASGITransport so no real server is started.
    Manually sets app.state.session_manager since ASGITransport
    does not trigger the FastAPI lifespan context manager.
    The mock_llm fixture is included to ensure all LLM calls are faked.
    """
    from src.api.main import app
    from src.api.session_manager import SessionManager

    app.state.session_manager = SessionManager()

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://test"
    ) as client:
        yield client
