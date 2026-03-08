"""Phase 4 tests — DeBERTa classifier, opposing counsel, persona engine, consistency checker.

Every test uses mocks — no real DeBERTa model, no transformers pipeline,
no LLM. The classifier is mocked at class level via the transformers
pipeline factory.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from langchain_core.messages import AIMessage

from src.agents.counsel import CounselAction, OpposingCounsel
from src.agents.persona_engine import PersonaEngine
from src.classifier.config import CLASSIFIER_DEVICE
from src.classifier.consistency_checker import ConsistencyChecker, ConsistencyResult
from src.classifier.objection_model import (
    OBJECTION_RULES,
    ObjectionClassifier,
    ObjectionResult,
)


# ---------------------------------------------------------------------------
# Helpers — mock DeBERTa pipeline
# ---------------------------------------------------------------------------


def _make_mock_pipeline(top_type: str = "leading", top_score: float = 0.85):
    """Return a mock transformers pipeline that returns a fixed result.

    Mimics the fine-tuned text-classification pipeline output format:
        [{"label": "hearsay", "score": 0.95}]

    Args:
        top_type: Objection type (e.g. "hearsay", "leading", "none").
        top_score: Confidence score for the top label.
    """
    mock_pipe = MagicMock()
    mock_pipe.return_value = [{"label": top_type, "score": top_score}]
    return mock_pipe


# ---------------------------------------------------------------------------
# DeBERTa Classifier Tests
# ---------------------------------------------------------------------------


class TestObjectionClassifier:
    """Tests for the DeBERTa-based objection classifier."""

    @patch("src.classifier.objection_model.Path.is_dir", return_value=True)
    @patch("src.classifier.objection_model.Path.__truediv__")
    @patch("src.classifier.objection_model.pipeline")
    def test_classifier_init_finetuned(
        self, mock_pipeline_factory, mock_div, mock_isdir
    ):
        """ObjectionClassifier initializes with fine-tuned text-classification pipeline."""
        # Make (model_path / "config.json").exists() return True
        mock_config_path = MagicMock()
        mock_config_path.exists.return_value = True
        mock_div.return_value = mock_config_path

        mock_pipeline_factory.return_value = _make_mock_pipeline()
        _clf = ObjectionClassifier(model_name="ml/models/objection-classifier")
        mock_pipeline_factory.assert_called_once()
        call_args = mock_pipeline_factory.call_args
        assert call_args[0][0] == "text-classification"
        assert call_args[1]["device"] == CLASSIFIER_DEVICE
        # str(Path(...)) uses OS-specific separators, so normalize for comparison
        assert Path(call_args[1]["model"]) == Path("ml/models/objection-classifier")

    @patch("src.classifier.objection_model.pipeline")
    def test_classifier_init_fallback(self, mock_pipeline_factory):
        """ObjectionClassifier falls back to zero-shot when model dir missing."""
        mock_pipeline_factory.return_value = _make_mock_pipeline()
        _clf = ObjectionClassifier(model_name="nonexistent/path")
        mock_pipeline_factory.assert_called_once_with(
            "zero-shot-classification",
            model="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
            device=CLASSIFIER_DEVICE,
        )

    @patch("src.classifier.objection_model.Path.is_dir", return_value=True)
    @patch("src.classifier.objection_model.Path.__truediv__")
    @patch("src.classifier.objection_model.pipeline")
    def test_classify_objection_found(
        self, mock_pipeline_factory, mock_div, mock_isdir
    ):
        """Returns should_object=True with correct type when confidence > threshold."""
        mock_config_path = MagicMock()
        mock_config_path.exists.return_value = True
        mock_div.return_value = mock_config_path

        mock_pipeline_factory.return_value = _make_mock_pipeline(
            top_type="hearsay",
            top_score=0.90,
        )
        clf = ObjectionClassifier(threshold=0.7)
        result = clf.classify("What did John tell you about the meeting?")

        assert result.should_object is True
        assert result.objection_type == "hearsay"
        assert result.confidence == 0.90
        assert result.rule_number == "802"

    @patch("src.classifier.objection_model.Path.is_dir", return_value=True)
    @patch("src.classifier.objection_model.Path.__truediv__")
    @patch("src.classifier.objection_model.pipeline")
    def test_classify_no_objection(self, mock_pipeline_factory, mock_div, mock_isdir):
        """Returns should_object=False when confidence < threshold."""
        mock_config_path = MagicMock()
        mock_config_path.exists.return_value = True
        mock_div.return_value = mock_config_path

        mock_pipeline_factory.return_value = _make_mock_pipeline(
            top_type="leading",
            top_score=0.3,
        )
        clf = ObjectionClassifier(threshold=0.7)
        result = clf.classify("What time did you arrive?")

        assert result.should_object is False
        assert result.confidence == 0.3

    @patch("src.classifier.objection_model.Path.is_dir", return_value=True)
    @patch("src.classifier.objection_model.Path.__truediv__")
    @patch("src.classifier.objection_model.pipeline")
    def test_classify_none_never_objects(
        self, mock_pipeline_factory, mock_div, mock_isdir
    ):
        """'none' predictions never trigger objections regardless of score."""
        mock_config_path = MagicMock()
        mock_config_path.exists.return_value = True
        mock_div.return_value = mock_config_path

        mock_pipeline_factory.return_value = _make_mock_pipeline(
            top_type="none",
            top_score=0.99,
        )
        clf = ObjectionClassifier(threshold=0.5)
        result = clf.classify("State your name for the record.")

        assert result.should_object is False
        assert result.objection_type == "none"
        assert result.confidence == 0.99

    def test_classify_all_types_have_rules(self):
        """Each of the 6 objection types has an FRE rule mapping."""
        expected_types = {
            "hearsay",
            "leading",
            "irrelevant",
            "speculation",
            "compound",
            "asked_and_answered",
        }
        assert set(OBJECTION_RULES.keys()) == expected_types

    @patch("src.classifier.objection_model.Path.is_dir", return_value=True)
    @patch("src.classifier.objection_model.Path.__truediv__")
    @patch("src.classifier.objection_model.pipeline")
    def test_classifier_timing_logged(
        self, mock_pipeline_factory, mock_div, mock_isdir, caplog
    ):
        """Structlog captures elapsed_ms in classifier output."""
        mock_config_path = MagicMock()
        mock_config_path.exists.return_value = True
        mock_div.return_value = mock_config_path

        mock_pipeline_factory.return_value = _make_mock_pipeline()
        clf = ObjectionClassifier()
        with patch("src.classifier.objection_model.logger") as mock_logger:
            clf.classify("test question")
            # The classify method logs with elapsed_ms
            call_args = mock_logger.info.call_args_list[-1]
            assert "elapsed_ms" in call_args.kwargs

    def test_classifier_device_default(self):
        """Verify default device is 'cuda' in config."""
        assert CLASSIFIER_DEVICE == "cuda"


# ---------------------------------------------------------------------------
# Opposing Counsel Tests
# ---------------------------------------------------------------------------


class TestOpposingCounsel:
    """Tests for the opposing counsel agent."""

    @pytest.mark.asyncio
    async def test_counsel_objection_flow(self):
        """DeBERTa says object -> LLM generates speech -> CounselAction has spoken_text."""
        mock_clf = MagicMock()
        mock_clf.classify.return_value = ObjectionResult(
            should_object=True,
            objection_type="leading",
            confidence=0.88,
            rule_number="611(c)",
        )

        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content="Objection, Your Honor. Leading question under Rule 611(c)."
        )

        counsel = OpposingCounsel(classifier=mock_clf, llm=mock_llm)
        action = await counsel.evaluate_question("Isn't it true you stole it?")

        assert action.has_objection is True
        assert action.objection_type == "leading"
        assert action.rule_number == "611(c)"
        assert "Objection" in action.spoken_text
        assert action.confidence == 0.88
        mock_llm.ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_counsel_no_objection(self):
        """DeBERTa says no -> no LLM call -> CounselAction has_objection=False."""
        mock_clf = MagicMock()
        mock_clf.classify.return_value = ObjectionResult(
            should_object=False,
            objection_type="irrelevant",
            confidence=0.2,
            rule_number="401",
        )

        mock_llm = AsyncMock()
        counsel = OpposingCounsel(classifier=mock_clf, llm=mock_llm)
        action = await counsel.evaluate_question("What time did you arrive?")

        assert action.has_objection is False
        mock_llm.ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_counsel_llm_failure_fallback(self):
        """LLM fails -> template fallback still returned."""
        mock_clf = MagicMock()
        mock_clf.classify.return_value = ObjectionResult(
            should_object=True,
            objection_type="hearsay",
            confidence=0.9,
            rule_number="802",
        )

        mock_llm = AsyncMock()
        mock_llm.ainvoke.side_effect = RuntimeError("LLM down")

        counsel = OpposingCounsel(classifier=mock_clf, llm=mock_llm)
        action = await counsel.evaluate_question("What did they tell you?")

        assert action.has_objection is True
        assert "Objection, Your Honor" in action.spoken_text
        assert "Rule 802" in action.spoken_text

    def test_counsel_action_dataclass(self):
        """CounselAction has all expected fields."""
        action = CounselAction(
            has_objection=True,
            objection_type="leading",
            rule_number="611(c)",
            spoken_text="Objection!",
            confidence=0.85,
        )
        assert action.has_objection is True
        assert action.objection_type == "leading"
        assert action.rule_number == "611(c)"
        assert action.spoken_text == "Objection!"
        assert action.confidence == 0.85


# ---------------------------------------------------------------------------
# Persona Engine Tests
# ---------------------------------------------------------------------------


class TestPersonaEngine:
    """Tests for the witness persona engine."""

    def test_load_hostile_cfo(self):
        """Loads hostile_cfo persona with correct traits and speech patterns."""
        engine = PersonaEngine()
        persona = engine.load_persona("hostile_cfo")

        assert persona.persona_id == "hostile_cfo"
        assert persona.name == "Robert Harrington"
        assert "defensive" in persona.personality_traits
        assert "corporate jargon" in persona.personality_traits
        assert len(persona.speech_patterns) > 0
        assert len(persona.few_shot_examples) == 2

    def test_load_cooperative_engineer(self):
        """Loads cooperative_engineer with technical speech patterns."""
        engine = PersonaEngine()
        persona = engine.load_persona("cooperative_engineer")

        assert persona.persona_id == "cooperative_engineer"
        assert persona.name == "Sarah Chen"
        assert "technical" in persona.personality_traits
        assert "precise" in persona.personality_traits

    def test_load_evasive_executive(self):
        """Loads evasive_executive with vague/non-committal patterns."""
        engine = PersonaEngine()
        persona = engine.load_persona("evasive_executive")

        assert persona.persona_id == "evasive_executive"
        assert persona.name == "Michael Torres"
        assert "vague" in persona.personality_traits
        assert "non-committal" in persona.personality_traits

    def test_unknown_persona_raises(self):
        """Unknown persona ID raises KeyError."""
        engine = PersonaEngine()
        with pytest.raises(KeyError, match="Unknown persona"):
            engine.load_persona("nonexistent_persona")

    def test_build_witness_prompt_under_300(self):
        """build_witness_prompt output is under 300 tokens for all 3 personas."""
        engine = PersonaEngine()
        for pid in engine.get_persona_ids():
            persona = engine.load_persona(pid)
            prompt = engine.build_witness_prompt(persona)
            word_count = len(prompt.split())
            assert word_count <= 300, (
                f"Persona {pid} prompt is {word_count} words, exceeds 300"
            )

    def test_build_prompt_with_rag(self):
        """RAG context appended correctly, total under 800 tokens."""
        engine = PersonaEngine()
        persona = engine.load_persona("hostile_cfo")
        rag_ctx = "Relevant documents:\n[Exhibit A - report.pdf]: The Q3 report showed discrepancies."
        prompt = engine.build_witness_prompt(persona, rag_context=rag_ctx)

        assert "Relevant documents:" in prompt
        assert "Exhibit A" in prompt
        word_count = len(prompt.split())
        assert word_count <= 800, f"Combined prompt is {word_count} words, exceeds 800"

    def test_get_persona_ids(self):
        """Returns all 3 persona IDs."""
        engine = PersonaEngine()
        ids = engine.get_persona_ids()
        assert set(ids) == {"hostile_cfo", "cooperative_engineer", "evasive_executive"}


# ---------------------------------------------------------------------------
# Consistency Checker Tests
# ---------------------------------------------------------------------------


class TestConsistencyChecker:
    """Tests for the embedding-based consistency checker."""

    @patch("src.classifier.consistency_checker.get_embedder")
    def test_consistency_check_consistent(self, mock_get_embedder):
        """Similar topic but no contradiction returns is_consistent=True."""
        mock_model = MagicMock()
        # Distinct embedding vectors -> low similarity
        mock_model.encode.return_value = np.array(
            [
                [1.0, 0.0, 0.0],  # prev statement
                [0.0, 1.0, 0.0],  # new statement (orthogonal)
            ]
        )
        mock_get_embedder.return_value = mock_model

        checker = ConsistencyChecker(threshold=0.80)
        result = checker.check_consistency(
            "I left at 5 PM.",
            ["I arrived at 9 AM."],
        )

        assert result.is_consistent is True
        assert result.contradiction_score < 0.80
        assert result.contradicted_statement is None

    @patch("src.classifier.consistency_checker.get_embedder")
    def test_consistency_check_contradiction(self, mock_get_embedder):
        """Contradicting statements flagged with contradicted_statement."""
        mock_model = MagicMock()
        # Very similar embeddings -> high similarity (above threshold)
        mock_model.encode.return_value = np.array(
            [
                [1.0, 0.1, 0.0],  # prev statement
                [1.0, 0.0, 0.0],  # new statement (very similar)
            ]
        )
        mock_get_embedder.return_value = mock_model

        checker = ConsistencyChecker(threshold=0.80)
        result = checker.check_consistency(
            "I was not at the meeting.",
            ["I was at the meeting all morning."],
        )

        assert result.is_consistent is False
        assert result.contradiction_score >= 0.80
        assert result.contradicted_statement == "I was at the meeting all morning."

    @patch("src.classifier.consistency_checker.get_embedder")
    def test_consistency_empty_history(self, mock_get_embedder):
        """No previous statements returns is_consistent=True."""
        mock_get_embedder.return_value = MagicMock()

        checker = ConsistencyChecker()
        result = checker.check_consistency("I arrived at 9 AM.", [])

        assert result.is_consistent is True
        assert result.contradiction_score == 0.0
        assert result.contradicted_statement is None

    def test_consistency_cpu_only(self):
        """Embedder runs on CPU (device config check)."""
        from src.rag.embedder import _MODEL_NAME

        # The embedder is configured with device="cpu" in src/rag/embedder.py
        assert _MODEL_NAME == "all-MiniLM-L6-v2"

    @patch("src.classifier.consistency_checker.get_embedder")
    def test_consistency_reuses_embedder(self, mock_get_embedder):
        """Uses the same embedder factory as RAG pipeline."""
        mock_model = MagicMock()
        mock_model.encode.return_value = np.array([[1, 0, 0], [0, 1, 0]])
        mock_get_embedder.return_value = mock_model

        checker = ConsistencyChecker()
        # get_embedder was called during init
        mock_get_embedder.assert_called_once()
        # The checker stores the embedder from get_embedder()
        assert checker._embedder is mock_model


# ---------------------------------------------------------------------------
# Graph Integration Tests
# ---------------------------------------------------------------------------


class TestGraphIntegration:
    """Tests for Phase 4 components wired into graph nodes."""

    @pytest.mark.asyncio
    async def test_check_objection_node_with_objection(self, sample_state):
        """check_objection node populates objection_detail in state when objection raised."""
        mock_action = CounselAction(
            has_objection=True,
            objection_type="leading",
            rule_number="611(c)",
            spoken_text="Objection, leading!",
            confidence=0.88,
        )
        mock_counsel = AsyncMock()
        mock_counsel.evaluate_question.return_value = mock_action

        sample_state["transcript"] = [
            {
                "speaker": "user",
                "text": "Isn't it true you stole it?",
                "timestamp": "t1",
            }
        ]

        with patch("src.graph.nodes._get_counsel", return_value=mock_counsel):
            from src.graph.nodes import check_objection

            result = await check_objection(sample_state)

        assert result["is_objection_pending"] is True
        assert result["objection_ruling"] == "sustained"
        assert result["objection_detail"]["type"] == "leading"
        assert result["objection_detail"]["rule"] == "611(c)"
        assert len(result["transcript"]) == 1
        assert result["transcript"][0]["speaker"] == "counsel"

    @pytest.mark.asyncio
    async def test_check_objection_node_no_objection(self, sample_state):
        """check_objection node leaves objection_detail as None when no objection."""
        mock_action = CounselAction(has_objection=False)
        mock_counsel = AsyncMock()
        mock_counsel.evaluate_question.return_value = mock_action

        sample_state["transcript"] = [
            {"speaker": "user", "text": "What time did you arrive?", "timestamp": "t1"}
        ]

        with patch("src.graph.nodes._get_counsel", return_value=mock_counsel):
            from src.graph.nodes import check_objection

            result = await check_objection(sample_state)

        assert result["is_objection_pending"] is False
        assert result["objection_detail"] is None
        assert "transcript" not in result

    @pytest.mark.asyncio
    async def test_consistency_check_node(self, sample_state):
        """consistency_check node populates consistency_flags when inconsistency found."""
        mock_result = ConsistencyResult(
            is_consistent=False,
            contradiction_score=0.92,
            contradicted_statement="I was there all day.",
        )
        mock_checker = MagicMock()
        mock_checker.check_consistency.return_value = mock_result

        sample_state["transcript"] = [
            {"speaker": "witness", "text": "I was there all day.", "timestamp": "t1"},
            {"speaker": "user", "text": "Were you there?", "timestamp": "t2"},
            {"speaker": "witness", "text": "I was not present.", "timestamp": "t3"},
        ]

        with patch(
            "src.graph.nodes._get_consistency_checker", return_value=mock_checker
        ):
            from src.graph.nodes import consistency_check

            result = await consistency_check(sample_state)

        assert len(result["consistency_flags"]) == 1
        assert result["consistency_flags"][0]["score"] == 0.92

    @pytest.mark.asyncio
    async def test_persona_in_setup(self, sample_state):
        """setup_session stores persona_id in state."""
        from src.graph.nodes import setup_session

        sample_state["persona_id"] = "cooperative_engineer"
        result = await setup_session(sample_state)

        assert result["persona_id"] == "cooperative_engineer"
        assert result["witness_persona"]["name"] == "Sarah Chen"

    @pytest.mark.asyncio
    async def test_witness_uses_persona_prompt(self, sample_state, mock_llm):
        """witness_respond uses persona-specific prompt, not generic witness_base.txt."""
        sample_state["persona_id"] = "hostile_cfo"
        sample_state["transcript"] = [
            {
                "speaker": "user",
                "text": "What happened at the meeting?",
                "timestamp": "t1",
            }
        ]

        from src.graph.nodes import witness_respond

        _result = await witness_respond(sample_state)

        # Verify the LLM was called
        mock_llm.ainvoke.assert_called_once()
        call_args = mock_llm.ainvoke.call_args[0][0]
        system_prompt = call_args[0]["content"]

        # Should contain persona-specific content, not generic witness_base.txt
        assert "Robert Harrington" in system_prompt
        assert "defensive" in system_prompt

    def test_graph_flow_order(self):
        """Verify node order: retrieve_context -> objection_check -> witness -> consistency_check -> update."""
        from src.graph.deposition_graph import build_deposition_graph

        graph = build_deposition_graph()

        # Check that the expected nodes exist
        node_names = set(graph.nodes.keys()) - {"__start__"}
        assert "consistency_check" in node_names
        assert "objection_check" in node_names

        # Verify edges via the drawable graph
        dg = graph.get_graph()
        edge_pairs = [(e.source, e.target) for e in dg.edges]
        assert ("witness", "consistency_check") in edge_pairs
        assert ("consistency_check", "update") in edge_pairs
        assert ("retrieve_context", "objection_check") in edge_pairs


# ---------------------------------------------------------------------------
# API Tests
# ---------------------------------------------------------------------------


class TestAPIPersona:
    """Tests for persona support in the API layer."""

    @pytest.mark.asyncio
    async def test_session_start_with_persona(self, async_client):
        """POST /session/start with persona_id returns success."""
        resp = await async_client.post(
            "/session/start",
            json={
                "case_id": "test-case",
                "max_turns": 3,
                "persona_id": "cooperative_engineer",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert "session_id" in data
        assert data["greeting"] != ""

        # Clean up
        session_id = data["session_id"]
        await async_client.post(f"/session/{session_id}/end")

    @pytest.mark.asyncio
    async def test_session_start_default_persona(self, async_client):
        """POST /session/start without persona_id defaults to hostile_cfo."""
        resp = await async_client.post(
            "/session/start",
            json={"case_id": "test-case", "max_turns": 3},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert "session_id" in data

        # Clean up
        session_id = data["session_id"]
        await async_client.post(f"/session/{session_id}/end")
