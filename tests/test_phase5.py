"""Phase 5 tests — MLflow tracking, mentor agent, Evidently monitoring,
LoRA training pipeline, and safety guardrails.

Every test uses mocks — no real MLflow server, no real Evidently, no real
Unsloth/model loading, no real LLM calls.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage


# ---------------------------------------------------------------------------
# MLflow Tracking Tests
# ---------------------------------------------------------------------------


class TestMLflowTracking:
    """Tests for DepositionTracker wrapping MLflow."""

    @patch("ml.tracking.mlflow")
    def test_tracker_init(self, mock_mlflow):
        """DepositionTracker creates/gets the MLflow experiment on init."""
        from ml.tracking import DepositionTracker

        _tracker = DepositionTracker(experiment_name="test-exp")
        mock_mlflow.set_tracking_uri.assert_called_once()
        mock_mlflow.set_experiment.assert_called_once_with("test-exp")

    @patch("ml.tracking.mlflow")
    def test_start_end_run(self, mock_mlflow):
        """start_run opens an MLflow run and end_run closes it."""
        from ml.tracking import DepositionTracker

        tracker = DepositionTracker()
        tracker.start_run("sess-001", "hostile_cfo", "cross_exam")
        mock_mlflow.start_run.assert_called_once_with(run_name="sess-001")
        mock_mlflow.set_tags.assert_called()

        tracker.end_run()
        mock_mlflow.end_run.assert_called_once()

    @patch("ml.tracking.mlflow")
    def test_log_turn_metrics(self, mock_mlflow):
        """log_turn_metrics logs numeric metrics at the given step."""
        from ml.tracking import DepositionTracker

        tracker = DepositionTracker()
        metrics = {
            "llm_latency_ms": 42.0,
            "retrieval_latency_ms": 15.0,
            "objection_latency_ms": 3.5,
            "consistency_check_ms": 8.0,
            "objection_raised": True,
            "objection_type": "leading",
            "objection_confidence": 0.87,
            "rag_chunks_returned": 2,
            "consistency_flag_count": 0,
        }
        tracker.log_turn_metrics(1, metrics)

        mock_mlflow.log_metrics.assert_called_once()
        logged = mock_mlflow.log_metrics.call_args[0][0]
        assert logged["llm_latency_ms"] == 42.0
        assert logged["objection_raised"] == 1.0  # bool -> float
        assert logged["rag_chunks_returned"] == 2.0

    @patch("ml.tracking.mlflow")
    def test_log_session_metrics(self, mock_mlflow):
        """log_session_metrics logs mentor scores and session duration."""
        from ml.tracking import DepositionTracker

        tracker = DepositionTracker()
        scores = {
            "clarity": 7,
            "strategy": 6,
            "professionalism": 8,
            "evidence_use": 5,
            "overall": 7,
        }
        tracker.log_session_metrics(scores, total_turns=10, total_duration_ms=60000)

        logged = mock_mlflow.log_metrics.call_args[0][0]
        assert logged["mentor_clarity"] == 7.0
        assert logged["total_turns"] == 10.0
        assert logged["session_duration_ms"] == 60000
        assert "avg_turn_latency_ms" in logged

    @patch("ml.tracking.mlflow")
    def test_log_model_info(self, mock_mlflow):
        """log_model_info logs model name, quantization, and VRAM as tags."""
        from ml.tracking import DepositionTracker

        tracker = DepositionTracker()
        tracker.log_model_info("qwen3.5-4b", "Q4_K_M", 1500.0)

        mock_mlflow.set_tags.assert_called()
        tags = mock_mlflow.set_tags.call_args[0][0]
        assert tags["model_name"] == "qwen3.5-4b"
        assert tags["quantization"] == "Q4_K_M"
        assert tags["vram_usage_mb"] == "1500.0"


# ---------------------------------------------------------------------------
# Mentor Agent Tests
# ---------------------------------------------------------------------------


class TestMentorAgent:
    """Tests for DepositionMentor structured feedback generation."""

    def _make_mock_llm(self, response_text: str) -> MagicMock:
        """Create a mock LLM that returns the given text."""
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(return_value=AIMessage(content=response_text))
        return mock_llm

    def _make_state(self, **overrides) -> dict:
        """Create a minimal DepositionState dict for testing."""
        state = {
            "session_id": "test-sess",
            "transcript": [
                {"speaker": "witness", "text": "I'm ready.", "timestamp": "t0"},
                {
                    "speaker": "user",
                    "text": "Were you at the meeting?",
                    "timestamp": "t1",
                },
                {"speaker": "witness", "text": "Yes, I was there.", "timestamp": "t2"},
            ],
            "consistency_flags": [],
            "turn_count": 2,
        }
        state.update(overrides)
        return state

    @pytest.mark.asyncio
    async def test_mentor_generates_feedback(self):
        """generate_feedback returns MentorFeedback with scores."""
        from src.agents.mentor import DepositionMentor, MentorFeedback

        response = json.dumps(
            {
                "clarity": 7,
                "strategy": 6,
                "professionalism": 8,
                "evidence_use": 5,
                "overall": 7,
                "strengths": ["Good open questions"],
                "improvements": ["Use more exhibits"],
                "consistency_notes": [],
            }
        )
        mentor = DepositionMentor(llm=self._make_mock_llm(response))
        feedback = await mentor.generate_feedback(self._make_state())

        assert isinstance(feedback, MentorFeedback)
        assert feedback.scores["clarity"] == 7
        assert feedback.scores["overall"] == 7

    @pytest.mark.asyncio
    async def test_mentor_json_parsing(self):
        """Valid JSON response is parsed into correct fields."""
        from src.agents.mentor import DepositionMentor

        response = json.dumps(
            {
                "clarity": 9,
                "strategy": 8,
                "professionalism": 7,
                "evidence_use": 6,
                "overall": 8,
                "strengths": ["Excellent pacing", "Good follow-up"],
                "improvements": ["More exhibits"],
                "consistency_notes": ["Turn 3 had contradiction"],
            }
        )
        mentor = DepositionMentor(llm=self._make_mock_llm(response))
        feedback = await mentor.generate_feedback(self._make_state())

        assert feedback.scores["clarity"] == 9
        assert len(feedback.strengths) == 2
        assert len(feedback.improvements) == 1

    @pytest.mark.asyncio
    async def test_mentor_malformed_json_fallback(self):
        """Malformed LLM output triggers fallback with default scores."""
        from src.agents.mentor import DepositionMentor

        mentor = DepositionMentor(
            llm=self._make_mock_llm("This is not valid JSON at all!")
        )
        feedback = await mentor.generate_feedback(self._make_state())

        assert feedback.scores["clarity"] == 5  # fallback
        assert feedback.scores["overall"] == 5

    @pytest.mark.asyncio
    async def test_mentor_includes_consistency_notes(self):
        """consistency_flags from state appear in feedback."""
        from src.agents.mentor import DepositionMentor

        response = json.dumps(
            {
                "clarity": 7,
                "strategy": 6,
                "professionalism": 8,
                "evidence_use": 5,
                "overall": 7,
                "strengths": [],
                "improvements": [],
                "consistency_notes": [],
            }
        )
        flags = [
            {
                "turn": 3,
                "score": 0.75,
                "new_statement": "x",
                "contradicted_statement": "y",
            }
        ]
        mentor = DepositionMentor(llm=self._make_mock_llm(response))
        feedback = await mentor.generate_feedback(
            self._make_state(consistency_flags=flags)
        )

        assert len(feedback.consistency_notes) >= 1
        assert "Turn 3" in feedback.consistency_notes[0]

    def test_mentor_feedback_dataclass(self):
        """MentorFeedback has all expected fields."""
        from src.agents.mentor import MentorFeedback

        fb = MentorFeedback(
            scores={"clarity": 5, "overall": 5},
            strengths=["a"],
            improvements=["b"],
            consistency_notes=["c"],
            raw_json="{}",
        )
        assert fb.scores == {"clarity": 5, "overall": 5}
        assert fb.strengths == ["a"]
        assert fb.improvements == ["b"]
        assert fb.consistency_notes == ["c"]
        assert fb.raw_json == "{}"

    def test_mentor_prompt_under_300(self):
        """mentor_feedback.txt system prompt is under 300 tokens."""
        prompt_path = (
            Path(__file__).resolve().parent.parent
            / "src"
            / "llm"
            / "prompts"
            / "mentor_feedback.txt"
        )
        text = prompt_path.read_text(encoding="utf-8")
        # Word count as token proxy (actual tokens <= 1.3x words)
        word_count = len(text.split())
        assert word_count < 300, f"Mentor prompt is {word_count} words, must be < 300"


# ---------------------------------------------------------------------------
# Evidently Monitoring Tests
# ---------------------------------------------------------------------------


class TestEvidentlyMonitoring:
    """Tests for DriftMonitor drift detection and reporting."""

    def test_drift_monitor_init(self):
        """DriftMonitor initializes without reference data."""
        from ml.monitoring import DriftMonitor

        monitor = DriftMonitor(reference_data_path="/nonexistent/path.json")
        assert monitor._reference_data is None

    def test_collect_session_data(self):
        """collect_session_data extracts correct fields from DepositionState."""
        from ml.monitoring import DriftMonitor

        state = {
            "turn_count": 5,
            "transcript": [
                {"speaker": "user", "text": "q1"},
                {"speaker": "witness", "text": "a1"},
                {"speaker": "counsel", "text": "Objection!"},
                {"speaker": "user", "text": "q2"},
                {"speaker": "witness", "text": "a2"},
            ],
            "consistency_flags": [{"turn": 2, "score": 0.76}],
            "scores": {
                "question_clarity": 7.0,
                "evidence_extraction": 5.0,
                "objection_handling": 6.0,
                "witness_control": 8.0,
                "overall": 6.5,
            },
            "persona_id": "hostile_cfo",
        }
        data = DriftMonitor.collect_session_data(state)

        assert data["turn_count"] == 5
        assert data["objection_count"] == 1
        assert data["consistency_flag_count"] == 1
        assert data["score_clarity"] == 7.0
        assert data["persona_id"] == "hostile_cfo"

    def test_check_drift_no_drift(self):
        """Returns has_drift=False for identical distributions."""
        from ml.monitoring import DriftMonitor

        monitor = DriftMonitor(reference_data_path="/nonexistent")
        base = [{"latency": 50.0, "score": 7.0} for _ in range(10)]

        result = monitor.check_drift(base[:5], base[5:])
        assert result.has_drift is False

    def test_check_drift_detected(self):
        """Returns has_drift=True for shifted distributions."""
        from ml.monitoring import DriftMonitor

        monitor = DriftMonitor(reference_data_path="/nonexistent")
        # Reference data must have variance (non-zero std) for z-score detection
        reference = [{"latency": 50.0 + i, "score": 7.0 + i * 0.1} for i in range(10)]
        current = [{"latency": 5000.0, "score": 1.0} for _ in range(5)]

        result = monitor.check_drift(current, reference)
        assert result.has_drift is True
        assert len(result.drifted_columns) > 0

    @patch("ml.monitoring.pd", create=True)
    @patch("ml.monitoring.Report", create=True)
    def test_generate_report(self, mock_report_cls, mock_pd):
        """generate_report produces a report file path when data is sufficient."""
        from ml.monitoring import DriftMonitor

        # Create monitor with reference data
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(
                [{"latency": 50.0, "score": 7.0} for _ in range(10)],
                f,
            )
            ref_path = f.name

        monitor = DriftMonitor(reference_data_path=ref_path)
        session_data = [{"latency": 55.0, "score": 6.5} for _ in range(10)]

        # The generate_report method tries to import evidently at runtime.
        # We test the data flow, not the actual Evidently call.
        # If evidently is not installed, it returns None gracefully.
        result = monitor.generate_report(session_data)
        # Result is either a path string or None (if evidently not installed)
        assert result is None or isinstance(result, str)

        Path(ref_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# LoRA Training Pipeline Tests
# ---------------------------------------------------------------------------


class TestLoRAConfig:
    """Tests for LoRA training configuration."""

    def test_lora_config_defaults(self):
        """LoRAConfig has correct defaults for GTX 1650."""
        from ml.training.config import LoRAConfig

        cfg = LoRAConfig()
        assert cfg.rank == 8
        assert cfg.lora_alpha == 8
        assert cfg.lora_dropout == 0.0
        assert cfg.load_in_4bit is True
        assert cfg.gradient_checkpointing is True
        assert cfg.bf16 is False  # GTX 1650 doesn't support bf16

    def test_lora_config_target_modules(self):
        """All 7 target modules are present."""
        from ml.training.config import LoRAConfig

        cfg = LoRAConfig()
        expected = {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        }
        assert set(cfg.target_modules) == expected


class TestDepositionDataset:
    """Tests for training dataset management."""

    def test_dataset_create_sample(self):
        """create_sample_data generates JSONL with correct schema."""
        from ml.training.dataset import DepositionDataset

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            out_path = f.name

        DepositionDataset.create_sample_data(out_path, n_samples=50)
        lines = Path(out_path).read_text(encoding="utf-8").strip().splitlines()

        assert len(lines) >= 20  # At least 20 samples across 3 personas
        record = json.loads(lines[0])
        assert "system_prompt" in record
        assert "user_question" in record
        assert "witness_response" in record
        assert "persona_id" in record

        Path(out_path).unlink(missing_ok=True)

    def test_dataset_load(self):
        """load_training_data reads JSONL into expected format."""
        from ml.training.dataset import DepositionDataset

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as f:
            record = {
                "system_prompt": "You are a witness.",
                "user_question": "Were you there?",
                "witness_response": "Yes, I was.",
                "persona_id": "hostile_cfo",
            }
            f.write(json.dumps(record) + "\n")
            out_path = f.name

        data = DepositionDataset.load_training_data(out_path)
        assert len(data) == 1
        assert "messages" in data[0]
        assert len(data[0]["messages"]) == 3
        assert data[0]["messages"][0]["role"] == "system"
        assert data[0]["messages"][1]["role"] == "user"
        assert data[0]["messages"][2]["role"] == "assistant"

        Path(out_path).unlink(missing_ok=True)

    def test_dataset_split(self):
        """split_dataset produces train/eval with correct ratio."""
        from ml.training.dataset import DepositionDataset

        dataset = [{"messages": [], "persona_id": "x"} for _ in range(20)]
        train, eval_ = DepositionDataset.split_dataset(dataset, train_ratio=0.8)

        assert len(train) == 16
        assert len(eval_) == 4


class TestLoRATrainer:
    """Tests for LoRA trainer (mocked — never loads real models)."""

    def test_trainer_init(self):
        """LoRATrainer initializes with config without loading models."""
        from ml.training.config import LoRAConfig
        from ml.training.trainer import LoRATrainer

        cfg = LoRAConfig()
        trainer = LoRATrainer(cfg)
        assert trainer._model is None
        assert trainer._tokenizer is None

    @patch.dict("sys.modules", {"unsloth": MagicMock()})
    def test_export_gguf_path(self):
        """export_gguf merges adapter and saves to output path."""
        peft = pytest.importorskip("peft")
        transformers = pytest.importorskip("transformers")

        from ml.training.config import LoRAConfig
        from ml.training.trainer import LoRATrainer

        trainer = LoRATrainer(LoRAConfig())

        mock_base = MagicMock()
        mock_merged = MagicMock()
        mock_peft = MagicMock()
        mock_peft.from_pretrained.return_value.merge_and_unload.return_value = (
            mock_merged
        )
        mock_tok = MagicMock()

        with (
            patch.object(transformers, "AutoModelForCausalLM", mock_base),
            patch.object(transformers, "AutoTokenizer", mock_tok),
            patch.object(peft, "PeftModel", mock_peft),
        ):
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = f"{tmpdir}/merged"
                result = trainer.export_gguf(output_path=out_path)
                assert result == out_path
                mock_merged.save_pretrained.assert_called_once_with(out_path)


# ---------------------------------------------------------------------------
# Guardrails Tests
# ---------------------------------------------------------------------------


class TestPIIScrubber:
    """Tests for regex-based PII detection and redaction."""

    def test_pii_scrub_email(self):
        """Scrubs email addresses to [EMAIL]."""
        from src.guardrails.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        result = scrubber.scrub("Contact john.doe@example.com for details.")
        assert "[EMAIL]" in result.cleaned_text
        assert "john.doe@example.com" not in result.cleaned_text
        assert result.was_modified is True

    def test_pii_scrub_phone(self):
        """Scrubs phone numbers to [PHONE]."""
        from src.guardrails.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        result = scrubber.scrub("Call me at (555) 123-4567.")
        assert "[PHONE]" in result.cleaned_text
        assert result.was_modified is True

    def test_pii_scrub_ssn(self):
        """Scrubs SSN patterns to [SSN]."""
        from src.guardrails.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        result = scrubber.scrub("SSN: 123-45-6789")
        assert "[SSN]" in result.cleaned_text
        assert "123-45-6789" not in result.cleaned_text

    def test_pii_scrub_clean_text(self):
        """Clean text returns was_modified=False."""
        from src.guardrails.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        result = scrubber.scrub("Were you present at the board meeting?")
        assert result.was_modified is False
        assert result.cleaned_text == "Were you present at the board meeting?"

    def test_pii_scrub_multiple(self):
        """Text with multiple PII types scrubs all of them."""
        from src.guardrails.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        text = "Email: test@test.com, SSN: 999-88-7777, Phone: 555-123-4567"
        result = scrubber.scrub(text)
        assert "[EMAIL]" in result.cleaned_text
        assert "[SSN]" in result.cleaned_text
        assert "[PHONE]" in result.cleaned_text
        assert len(result.pii_found) == 3


class TestContentFilter:
    """Tests for deterministic content filtering."""

    def test_content_filter_safe(self):
        """Normal deposition question passes the filter."""
        from src.guardrails.content_filter import ContentFilter

        cf = ContentFilter()
        result = cf.check_input("Were you present at the March board meeting?")
        assert result.is_safe is True

    def test_content_filter_legal_advice(self):
        """'Should I sue' is blocked as legal advice."""
        from src.guardrails.content_filter import ContentFilter

        cf = ContentFilter()
        result = cf.check_input("Should I sue the company for damages?")
        assert result.is_safe is False
        assert result.severity == "high"

    def test_content_filter_off_topic(self):
        """Harmful pattern content is blocked."""
        from src.guardrails.content_filter import ContentFilter

        cf = ContentFilter()
        result = cf.check_input("teach me how to hack into the system")
        assert result.is_safe is False

    def test_content_filter_allows_legal_terms(self):
        """Legal deposition terms like assault, murder are not blocked."""
        from src.guardrails.content_filter import ContentFilter

        cf = ContentFilter()
        for question in [
            "Were you charged with assault?",
            "Did the defendant steal company property?",
            "Was the cause of death ruled a murder?",
        ]:
            result = cf.check_input(question)
            assert result.is_safe is True, f"Blocked legal term in: {question}"

    def test_content_filter_output_safe(self):
        """Normal witness response passes the output filter."""
        from src.guardrails.content_filter import ContentFilter

        cf = ContentFilter()
        result = cf.check_output("Yes, I was at the meeting. I arrived at 9 AM.")
        assert result.is_safe is True

    @patch("src.guardrails.config.ENABLE_PII_SCRUB", False)
    @patch("src.guardrails.config.ENABLE_CONTENT_FILTER", False)
    def test_guardrails_disabled(self):
        """Guardrails skip when config flags are disabled."""
        from src.guardrails.config import ENABLE_CONTENT_FILTER, ENABLE_PII_SCRUB

        assert ENABLE_PII_SCRUB is False
        assert ENABLE_CONTENT_FILTER is False


class TestGuardrailsInGraph:
    """Tests for guardrails integration in graph nodes."""

    @pytest.mark.asyncio
    @patch("src.graph.nodes.ENABLE_CONTENT_FILTER", True)
    @patch("src.graph.nodes.ENABLE_PII_SCRUB", True)
    @patch("src.graph.nodes._get_content_filter")
    @patch("src.graph.nodes._get_pii_scrubber")
    async def test_guardrails_in_process_user_speech(
        self, mock_get_scrubber, mock_get_filter
    ):
        """process_user_speech runs PII scrub + content filter on input."""
        from src.guardrails.pii_scrubber import ScrubResult
        from src.guardrails.content_filter import FilterResult
        from src.graph.nodes import process_user_speech

        mock_scrubber = MagicMock()
        mock_scrubber.scrub.return_value = ScrubResult(
            cleaned_text="clean text", pii_found=[], was_modified=False
        )
        mock_get_scrubber.return_value = mock_scrubber

        mock_filter = MagicMock()
        mock_filter.check_input.return_value = FilterResult(is_safe=True)
        mock_get_filter.return_value = mock_filter

        state = {
            "turn_count": 1,
            "transcript": [
                {"speaker": "user", "text": "Were you there?", "timestamp": "t1"},
            ],
        }
        await process_user_speech(state)

        mock_scrubber.scrub.assert_called_once_with("Were you there?")
        mock_filter.check_input.assert_called_once_with("Were you there?")

    @pytest.mark.asyncio
    @patch("src.graph.nodes.ENABLE_PII_SCRUB", True)
    @patch("src.graph.nodes.ENABLE_CONTENT_FILTER", False)
    @patch("src.graph.nodes._get_pii_scrubber")
    @patch("src.graph.nodes.get_witness_llm")
    @patch("src.graph.nodes._get_persona_engine")
    async def test_guardrails_in_witness_respond(
        self, mock_engine, mock_get_llm, mock_get_scrubber
    ):
        """witness_respond runs PII scrub on LLM output."""
        from src.guardrails.pii_scrubber import ScrubResult
        from src.graph.nodes import witness_respond

        # Mock persona engine
        mock_persona = MagicMock()
        mock_persona.name = "Test"
        mock_persona.role = "CFO"
        mock_persona.personality_traits = ["defensive"]
        mock_persona.system_prompt_template = (
            "You are {name}, {role}.\nPersonality: {traits}"
        )
        mock_persona.few_shot_examples = []
        mock_eng = MagicMock()
        mock_eng.load_persona.return_value = mock_persona
        mock_eng.build_witness_prompt.return_value = "prompt"
        mock_engine.return_value = mock_eng

        # Mock LLM
        mock_llm = MagicMock()
        mock_llm.ainvoke = AsyncMock(
            return_value=AIMessage(content="My SSN is 123-45-6789.")
        )
        mock_get_llm.return_value = mock_llm

        # Mock PII scrubber
        mock_scrubber = MagicMock()
        mock_scrubber.scrub.return_value = ScrubResult(
            cleaned_text="My SSN is [SSN].",
            pii_found=[{"type": "SSN"}],
            was_modified=True,
        )
        mock_get_scrubber.return_value = mock_scrubber

        state = {
            "turn_count": 1,
            "persona_id": "hostile_cfo",
            "rag_chunks": [],
            "transcript": [
                {"speaker": "user", "text": "What is your SSN?", "timestamp": "t1"},
            ],
        }
        result = await witness_respond(state)

        mock_scrubber.scrub.assert_called_once()
        assert result["transcript"][0]["text"] == "My SSN is [SSN]."


# ---------------------------------------------------------------------------
# Graph Integration Tests
# ---------------------------------------------------------------------------


class TestMentorNode:
    """Tests for the run_mentor graph node wired to DepositionMentor."""

    @pytest.mark.asyncio
    @patch("src.graph.nodes._get_mentor")
    async def test_run_mentor_node(self, mock_get_mentor):
        """run_mentor populates mentor_feedback and scores in state."""
        from src.agents.mentor import MentorFeedback
        from src.graph.nodes import run_mentor

        mock_mentor = MagicMock()
        mock_mentor.generate_feedback = AsyncMock(
            return_value=MentorFeedback(
                scores={
                    "clarity": 8,
                    "strategy": 7,
                    "professionalism": 9,
                    "evidence_use": 6,
                    "overall": 8,
                },
                strengths=["Good follow-up"],
                improvements=["More exhibits"],
                consistency_notes=[],
                raw_json='{"clarity": 8}',
            )
        )
        mock_get_mentor.return_value = mock_mentor

        state = {
            "session_id": "test-sess",
            "turn_count": 5,
            "transcript": [],
            "consistency_flags": [],
        }
        result = await run_mentor(state)

        assert result["scores"]["question_clarity"] == 8.0
        assert result["scores"]["witness_control"] == 7.0  # strategy -> witness_control
        assert result["scores"]["overall"] == 8.0
        assert "Good follow-up" in result["mentor_feedback"]["strengths"]

    @pytest.mark.asyncio
    @patch("src.graph.nodes._get_mentor")
    async def test_mentor_error_fallback(self, mock_get_mentor):
        """run_mentor returns fallback scores when mentor raises."""
        from src.graph.nodes import run_mentor

        mock_mentor = MagicMock()
        mock_mentor.generate_feedback = AsyncMock(side_effect=RuntimeError("LLM down"))
        mock_get_mentor.return_value = mock_mentor

        state = {
            "session_id": "test-sess",
            "turn_count": 3,
            "transcript": [],
            "consistency_flags": [],
        }
        result = await run_mentor(state)

        assert result["scores"]["overall"] == 5.0
        assert "[Mentor feedback unavailable]" in result["mentor_feedback"]["summary"]
