"""MLflow experiment tracking for deposition sessions.

Wraps the MLflow client to log per-turn metrics, session-level summaries,
and model metadata. All methods are synchronous (MLflow is sync); call
via asyncio.to_thread() from async graph nodes.

Usage:
    tracker = DepositionTracker()
    tracker.start_run("sess-001", "hostile_cfo", "cross_exam")
    tracker.log_turn_metrics(1, {"llm_latency_ms": 42.0})
    tracker.log_session_metrics(scores, total_turns=10, total_duration_ms=60000)
    tracker.end_run()
"""

from __future__ import annotations

import mlflow
import structlog

from ml.config import EXPERIMENT_NAME, MLFLOW_TRACKING_URI

logger = structlog.get_logger()


class DepositionTracker:
    """MLflow wrapper for tracking deposition session experiments."""

    def __init__(self, experiment_name: str = EXPERIMENT_NAME) -> None:
        """Initialise tracker and ensure the MLflow experiment exists.

        Args:
            experiment_name: MLflow experiment name to log runs under.
        """
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        self._experiment_name = experiment_name
        mlflow.set_experiment(experiment_name)
        logger.info(
            "tracker_init",
            experiment=experiment_name,
            tracking_uri=MLFLOW_TRACKING_URI,
        )

    def start_run(
        self,
        session_id: str,
        persona_id: str,
        scenario_type: str = "cross_exam",
    ) -> None:
        """Start an MLflow run for a deposition session.

        Args:
            session_id: Unique session identifier.
            persona_id: Witness persona used in this session.
            scenario_type: Type of scenario (cross_exam, direct_exam, etc.).
        """
        mlflow.start_run(run_name=session_id)
        mlflow.set_tags(
            {
                "session_id": session_id,
                "persona_id": persona_id,
                "scenario_type": scenario_type,
            }
        )
        logger.info(
            "tracker_start_run",
            session_id=session_id,
            persona_id=persona_id,
        )

    def log_turn_metrics(self, turn_number: int, metrics: dict) -> None:
        """Log per-turn metrics to the active MLflow run.

        Expected keys in metrics dict:
            llm_latency_ms, retrieval_latency_ms, objection_latency_ms,
            consistency_check_ms, objection_raised, objection_type,
            objection_confidence, rag_chunks_returned, consistency_flag_count

        Args:
            turn_number: 1-indexed turn within the session.
            metrics: Dict of metric name → value pairs.
        """
        numeric: dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                numeric[key] = 1.0 if value else 0.0
            elif isinstance(value, (int, float)):
                numeric[key] = float(value)
            # Skip non-numeric (e.g. objection_type string)

        mlflow.log_metrics(numeric, step=turn_number)

        # Log string tags separately
        if "objection_type" in metrics and metrics["objection_type"]:
            mlflow.set_tag(
                f"turn_{turn_number}_objection_type",
                str(metrics["objection_type"]),
            )

        logger.debug(
            "tracker_log_turn",
            turn=turn_number,
            metric_count=len(numeric),
        )

    def log_session_metrics(
        self,
        final_scores: dict,
        total_turns: int,
        total_duration_ms: float,
    ) -> None:
        """Log session-level summary metrics.

        Args:
            final_scores: Mentor scores dict with keys: clarity, strategy,
                professionalism, evidence_use, overall.
            total_turns: Number of examination turns completed.
            total_duration_ms: Total session wall-clock time in milliseconds.
        """
        session_metrics: dict[str, float] = {
            "total_turns": float(total_turns),
            "session_duration_ms": total_duration_ms,
        }

        # Map mentor score keys
        score_keys = [
            "clarity",
            "strategy",
            "professionalism",
            "evidence_use",
            "overall",
        ]
        for key in score_keys:
            if key in final_scores:
                session_metrics[f"mentor_{key}"] = float(final_scores[key])

        # Derived metrics
        if total_turns > 0 and total_duration_ms > 0:
            session_metrics["avg_turn_latency_ms"] = total_duration_ms / total_turns

        mlflow.log_metrics(session_metrics)
        logger.info(
            "tracker_log_session",
            total_turns=total_turns,
            duration_ms=total_duration_ms,
        )

    def log_model_info(
        self,
        model_name: str,
        quantization: str,
        vram_usage_mb: float,
    ) -> None:
        """Log model metadata as MLflow tags.

        Args:
            model_name: Model identifier (e.g. "qwen3.5-0.8b").
            quantization: Quantization format (e.g. "Q4_K_M").
            vram_usage_mb: Estimated VRAM usage in megabytes.
        """
        mlflow.set_tags(
            {
                "model_name": model_name,
                "quantization": quantization,
                "vram_usage_mb": str(vram_usage_mb),
            }
        )
        logger.debug(
            "tracker_log_model",
            model=model_name,
            quantization=quantization,
        )

    def end_run(self) -> None:
        """End the active MLflow run."""
        mlflow.end_run()
        logger.info("tracker_end_run")
