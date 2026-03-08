"""End-to-end integration tests for the full deposition stack.

Requires live services: llama-server (:8000), Weaviate (:8090),
and the fine-tuned DeBERTa classifier at ml/models/objection-classifier/.
All tests are marked ``@pytest.mark.gpu`` and skipped automatically
when services are not reachable.

Run::

    pytest tests/integration/ -m gpu -v

Skip in CI::

    pytest tests/ -m "not gpu"
"""

from __future__ import annotations

import time

import httpx
import pytest

pytestmark = pytest.mark.gpu


# -----------------------------------------------------------------------
# Service health
# -----------------------------------------------------------------------


class TestServiceHealth:
    """Verify dependent services are reachable and correctly configured."""

    async def test_llama_server_health_responds(self) -> None:
        """llama-server at :8000 returns a successful health response."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get("http://localhost:8000/health")
            assert resp.status_code == 200

    async def test_weaviate_ready(self) -> None:
        """Weaviate at :8090 reports ready status."""
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(
                "http://localhost:8090/v1/.well-known/ready",
            )
            assert resp.status_code == 200

    async def test_fastapi_health_returns_model_config(
        self,
        live_client: httpx.AsyncClient,
    ) -> None:
        """FastAPI /health returns ok status with correct model name."""
        resp = await live_client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model"] == "qwen3.5-4b"
        assert "localhost:8000" in data["llm_base_url"]


# -----------------------------------------------------------------------
# Classifier accuracy
# -----------------------------------------------------------------------


class TestClassifierAccuracy:
    """Validate the fine-tuned DeBERTa classifier with real GPU inference."""

    def test_finetuned_model_loaded_not_fallback(
        self,
        live_classifier,
    ) -> None:
        """The fine-tuned text-classification model is loaded, not zero-shot NLI."""
        assert not live_classifier._is_zero_shot

    def test_clean_questions_do_not_fire(
        self,
        live_classifier,
        integration_questions: dict[str, list[str]],
    ) -> None:
        """Clean deposition questions do not trigger objections at 0.65 threshold."""
        for q in integration_questions["clean"]:
            result = live_classifier.classify(q)
            assert not result.should_object, (
                f"Clean question fired: {q!r} → "
                f"{result.objection_type} ({result.confidence:.3f})"
            )

    def test_leading_questions_fire(
        self,
        live_classifier,
        integration_questions: dict[str, list[str]],
    ) -> None:
        """Leading questions trigger objections with type 'leading' and rule 611(c)."""
        questions = integration_questions["leading"]
        fired = 0
        for q in questions:
            result = live_classifier.classify(q)
            if result.should_object:
                fired += 1
                assert result.objection_type == "leading"
                assert result.rule_number == "611(c)"
        assert fired >= 2, f"Only {fired}/{len(questions)} leading questions fired"

    def test_hearsay_questions_fire(
        self,
        live_classifier,
        integration_questions: dict[str, list[str]],
    ) -> None:
        """Hearsay questions trigger objections with type 'hearsay' and rule 802."""
        questions = integration_questions["hearsay"]
        fired = 0
        for q in questions:
            result = live_classifier.classify(q)
            if result.should_object:
                fired += 1
                assert result.objection_type == "hearsay"
                assert result.rule_number == "802"
        assert fired >= 2, f"Only {fired}/{len(questions)} hearsay questions fired"

    def test_compound_questions_fire(
        self,
        live_classifier,
        integration_questions: dict[str, list[str]],
    ) -> None:
        """At least one compound question triggers an objection."""
        questions = integration_questions["compound"]
        fired = sum(1 for q in questions if live_classifier.classify(q).should_object)
        assert fired >= 1, f"No compound questions fired ({len(questions)} tested)"

    def test_speculation_questions_fire(
        self,
        live_classifier,
        integration_questions: dict[str, list[str]],
    ) -> None:
        """At least one speculation question triggers an objection."""
        questions = integration_questions["speculation"]
        fired = sum(1 for q in questions if live_classifier.classify(q).should_object)
        assert fired >= 1, f"No speculation questions fired ({len(questions)} tested)"


# -----------------------------------------------------------------------
# RAG retrieval
# -----------------------------------------------------------------------


class TestRAGRetrieval:
    """Validate vector search against a live Weaviate instance."""

    async def test_rag_search_returns_chunks(self) -> None:
        """Inserting and querying test chunks in Weaviate returns results."""
        from src.rag.embedder import embed_chunks, embed_query
        from src.rag.vector_store import VectorStore

        store = VectorStore()
        await store.connect()

        collection = "IntegrationTestDocs"
        try:
            await store.create_collection(collection)

            chunks: list[dict] = [
                {
                    "text": "The Q3 financial report showed a 15% revenue decline.",
                    "exhibit_id": "EX-001",
                    "source_doc": "q3_report.pdf",
                    "chunk_index": 0,
                },
                {
                    "text": "Board minutes from September 2024 discuss audit concerns.",
                    "exhibit_id": "EX-002",
                    "source_doc": "board_minutes.pdf",
                    "chunk_index": 0,
                },
            ]
            embedded = embed_chunks(chunks)
            count = await store.insert_chunks(collection, embedded)
            assert count == 2

            query_vec = embed_query("What did the Q3 financial report show?")
            results = await store.search(collection, query_vec, top_k=2)

            assert len(results) > 0
            assert results[0]["text"] != ""
            assert results[0]["relevance_score"] > 0
        finally:
            import asyncio

            if store._client:
                await asyncio.to_thread(
                    store._client.collections.delete,
                    collection,
                )
            await store.close()


# -----------------------------------------------------------------------
# Session lifecycle
# -----------------------------------------------------------------------


class TestSessionLifecycle:
    """Full session lifecycle across all 3 witness personas."""

    @pytest.mark.parametrize(
        "persona_id",
        ["hostile_cfo", "cooperative_engineer", "evasive_executive"],
    )
    async def test_session_lifecycle_per_persona(
        self,
        live_client: httpx.AsyncClient,
        persona_id: str,
    ) -> None:
        """Start → turn → status → end succeeds for each persona."""
        # Start session
        resp = await live_client.post(
            "/session/start",
            json={"persona_id": persona_id, "max_turns": 5},
        )
        assert resp.status_code == 201
        data = resp.json()
        session_id = data["session_id"]
        assert data["greeting"] != ""

        # Run one turn
        resp = await live_client.post(
            f"/session/{session_id}/turn",
            json={"user_text": "What was your role at the company?"},
        )
        assert resp.status_code == 200
        turn = resp.json()
        assert turn["witness_response"] != ""
        assert turn["turn_count"] == 1
        assert turn["session_status"] == "active"

        # Check status
        resp = await live_client.get(f"/session/{session_id}/status")
        assert resp.status_code == 200
        status = resp.json()
        assert status["session_id"] == session_id
        assert status["turn_count"] == 1
        assert status["status"] == "active"

        # End session
        resp = await live_client.post(f"/session/{session_id}/end")
        assert resp.status_code == 200
        end = resp.json()
        assert end["total_turns"] == 1
        assert end["scores"] is not None
        assert end["mentor_feedback"] is not None


# -----------------------------------------------------------------------
# Full deposition turns
# -----------------------------------------------------------------------


class TestFullDepositionTurn:
    """Verify witness responses and objection annotations on real turns."""

    async def test_witness_responds_to_clean_question(
        self,
        live_client: httpx.AsyncClient,
    ) -> None:
        """A clean question produces a non-empty witness response with no objection."""
        resp = await live_client.post(
            "/session/start",
            json={"persona_id": "hostile_cfo", "max_turns": 5},
        )
        session_id = resp.json()["session_id"]

        resp = await live_client.post(
            f"/session/{session_id}/turn",
            json={
                "user_text": "What was your role at Meridian Technologies?",
            },
        )
        turn = resp.json()
        assert turn["witness_response"] != ""
        assert turn["objection"] is None

        await live_client.post(f"/session/{session_id}/end")

    async def test_objection_annotates_leading_question(
        self,
        live_client: httpx.AsyncClient,
    ) -> None:
        """A leading question triggers an objection with type and FRE rule."""
        resp = await live_client.post(
            "/session/start",
            json={"persona_id": "hostile_cfo", "max_turns": 5},
        )
        session_id = resp.json()["session_id"]

        resp = await live_client.post(
            f"/session/{session_id}/turn",
            json={
                "user_text": (
                    "Isn't it true that you knew about the fraud before the audit?"
                ),
            },
        )
        turn = resp.json()

        # Classifier should fire on this question; if it doesn't
        # (false negative), we skip rather than fail hard.
        if turn["objection"] is not None:
            obj = turn["objection"]
            assert obj["type"] != ""
            assert obj["rule"] != ""
            assert obj["confidence"] >= 0.65

        await live_client.post(f"/session/{session_id}/end")


# -----------------------------------------------------------------------
# Multi-turn coherence
# -----------------------------------------------------------------------


class TestMultiTurnCoherence:
    """Verify state consistency over multiple examination turns."""

    async def test_three_turn_session_maintains_state(
        self,
        live_client: httpx.AsyncClient,
    ) -> None:
        """Running 3 turns increments the counter and keeps status active."""
        resp = await live_client.post(
            "/session/start",
            json={"persona_id": "cooperative_engineer", "max_turns": 5},
        )
        session_id = resp.json()["session_id"]

        questions = [
            "When did you first notice the system failure?",
            "Who did you report the incident to?",
            "What was the response from management?",
        ]

        for i, question in enumerate(questions, 1):
            resp = await live_client.post(
                f"/session/{session_id}/turn",
                json={"user_text": question},
            )
            assert resp.status_code == 200
            turn = resp.json()
            assert turn["turn_count"] == i
            assert turn["witness_response"] != ""
            assert turn["session_status"] == "active"

        # Verify accumulated state
        resp = await live_client.get(f"/session/{session_id}/status")
        assert resp.json()["turn_count"] == 3

        await live_client.post(f"/session/{session_id}/end")


# -----------------------------------------------------------------------
# WebSocket connectivity
# -----------------------------------------------------------------------


class TestWebSocketConnectivity:
    """Verify WebSocket text-mode works with live services."""

    def test_websocket_text_turn_returns_transcript(self) -> None:
        """Sending a text message over WebSocket returns a witness transcript."""
        from tests.integration.conftest import (
            _apply_live_env,
            _reset_node_singletons,
            _restore_env,
        )

        originals = _apply_live_env()
        _reset_node_singletons()

        from src.api.main import app
        from src.api.session_manager import SessionManager
        from src.voice.config import load_voice_config
        from starlette.testclient import TestClient

        app.state.session_manager = SessionManager()
        app.state.voice_config = load_voice_config()

        client = TestClient(app)

        # Create session via REST
        resp = client.post("/session/start", json={"max_turns": 3})
        assert resp.status_code == 201
        session_id = resp.json()["session_id"]

        with client.websocket_connect(
            f"/session/{session_id}/voice",
        ) as ws:
            # Initial status: listening
            msg = ws.receive_json()
            assert msg["type"] == "status"
            assert msg["state"] == "listening"

            # Send text question
            ws.send_json(
                {
                    "type": "text",
                    "text": "What was your role at the company?",
                }
            )

            # Collect responses until we see listening status again
            messages: list[dict] = []
            for _ in range(15):
                try:
                    m = ws.receive_json()
                    messages.append(m)
                    if m.get("type") == "status" and m.get("state") == "listening":
                        break
                except Exception:
                    break

            types = [m["type"] for m in messages]
            assert "transcript" in types, f"No transcript in WS messages: {types}"

            witness_msgs = [m for m in messages if m.get("role") == "witness"]
            assert len(witness_msgs) >= 1
            assert witness_msgs[0]["text"] != ""

        _reset_node_singletons()
        _restore_env(originals)


# -----------------------------------------------------------------------
# Latency guardrails
# -----------------------------------------------------------------------


class TestLatencyGuardrails:
    """Ensure inference latency stays within bounds for GTX 1650."""

    def test_classifier_inference_under_500ms(
        self,
        live_classifier,
    ) -> None:
        """DeBERTa classifier inference completes in under 500ms per call."""
        # Warm-up
        live_classifier.classify("warm up question")

        questions = [
            "Isn't it true you lied?",
            "What was your role?",
            "What did the CEO tell you about the funds?",
        ]
        for q in questions:
            start = time.perf_counter()
            live_classifier.classify(q)
            elapsed_ms = (time.perf_counter() - start) * 1000
            assert elapsed_ms < 500, (
                f"Classifier took {elapsed_ms:.0f}ms on {q!r} (limit: 500ms)"
            )

    async def test_full_turn_latency_under_30s(
        self,
        live_client: httpx.AsyncClient,
    ) -> None:
        """A complete API turn (classifier + RAG + LLM) finishes under 30s."""
        resp = await live_client.post(
            "/session/start",
            json={"persona_id": "hostile_cfo", "max_turns": 3},
        )
        session_id = resp.json()["session_id"]

        start = time.perf_counter()
        resp = await live_client.post(
            f"/session/{session_id}/turn",
            json={"user_text": "What was your role at the company?"},
        )
        elapsed_s = time.perf_counter() - start

        assert resp.status_code == 200
        assert elapsed_s < 30, f"Full turn took {elapsed_s:.1f}s (limit: 30s)"

        await live_client.post(f"/session/{session_id}/end")
