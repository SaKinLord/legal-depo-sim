"""Evidently AI drift monitoring for deposition sessions.

Detects distribution shifts in session metrics (latency, scores, objection
rates) across sessions. Reports are saved as HTML to ml/reports/.

Usage:
    monitor = DriftMonitor()
    result = monitor.check_drift(current_data, reference_data)
    monitor.generate_report(session_data)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import structlog

from ml.monitoring_config import DRIFT_THRESHOLD, REFERENCE_DATA_PATH, REPORTS_DIR
from src.graph.state import DepositionState

logger = structlog.get_logger()


@dataclass
class DriftResult:
    """Result of a drift check against reference data."""

    has_drift: bool
    drifted_columns: list[str] = field(default_factory=list)
    drift_score: float = 0.0


class DriftMonitor:
    """Monitors session metric distributions for drift using Evidently."""

    def __init__(self, reference_data_path: str | None = None) -> None:
        """Initialise the monitor, loading reference data if available.

        Args:
            reference_data_path: Path to reference dataset JSON. Defaults
                to config value. If the file doesn't exist, drift checks
                will return no-drift until reference data is collected.
        """
        self._reference_path = reference_data_path or REFERENCE_DATA_PATH
        self._reference_data: list[dict] | None = None
        self._load_reference()
        logger.info(
            "drift_monitor_init",
            reference_path=self._reference_path,
            has_reference=self._reference_data is not None,
        )

    def _load_reference(self) -> None:
        """Load reference dataset from disk if available."""
        ref_path = Path(self._reference_path)
        if ref_path.exists():
            try:
                self._reference_data = json.loads(ref_path.read_text(encoding="utf-8"))
                logger.info(
                    "reference_data_loaded",
                    samples=len(self._reference_data),
                )
            except (json.JSONDecodeError, OSError):
                logger.warning("reference_data_load_failed", exc_info=True)

    def generate_report(self, session_data: list[dict]) -> str | None:
        """Generate an Evidently drift report as HTML.

        Args:
            session_data: List of flat metric dicts from completed sessions.

        Returns:
            Path to the saved HTML report, or None if generation fails.
        """
        try:
            import pandas as pd
            from evidently import ColumnMapping
            from evidently.report import Report
            from evidently.metric_preset import DataDriftPreset
        except ImportError:
            logger.warning("evidently_not_installed")
            return None

        if not session_data:
            logger.warning("generate_report_no_data")
            return None

        current_df = pd.DataFrame(session_data)

        # Use reference data if available, otherwise split current data
        if self._reference_data and len(self._reference_data) >= 5:
            reference_df = pd.DataFrame(self._reference_data)
        elif len(session_data) >= 10:
            mid = len(session_data) // 2
            reference_df = pd.DataFrame(session_data[:mid])
            current_df = pd.DataFrame(session_data[mid:])
        else:
            logger.warning("insufficient_data_for_report", samples=len(session_data))
            return None

        # Select numeric columns only
        numeric_cols = [
            col
            for col in current_df.columns
            if current_df[col].dtype in ("float64", "int64", "float32", "int32")
            and col in reference_df.columns
        ]

        if not numeric_cols:
            logger.warning("no_numeric_columns_for_drift")
            return None

        column_mapping = ColumnMapping(
            numerical_features=numeric_cols,
        )

        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=reference_df[numeric_cols],
            current_data=current_df[numeric_cols],
            column_mapping=column_mapping,
        )

        # Save report
        reports_dir = Path(REPORTS_DIR)
        reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"drift_report_{timestamp}.html"
        report.save_html(str(report_path))

        logger.info("drift_report_saved", path=str(report_path))
        return str(report_path)

    def check_drift(
        self,
        current_data: list[dict],
        reference_data: list[dict] | None = None,
    ) -> DriftResult:
        """Quick drift check without full report generation.

        Compares mean and standard deviation of numeric columns between
        reference and current data. Uses a simple z-score approach for
        speed (<5ms).

        Args:
            current_data: Recent session metrics.
            reference_data: Baseline session metrics. Falls back to stored
                reference if not provided.

        Returns:
            DriftResult with drift status and details.
        """
        ref = reference_data or self._reference_data
        if not ref or len(ref) < 5 or len(current_data) < 3:
            return DriftResult(has_drift=False, drift_score=0.0)

        # Compute simple mean-shift detection on numeric fields
        numeric_keys = _extract_numeric_keys(ref[0])
        drifted: list[str] = []
        total_drift = 0.0

        for key in numeric_keys:
            ref_values = [
                r.get(key, 0) for r in ref if isinstance(r.get(key), (int, float))
            ]
            cur_values = [
                c.get(key, 0)
                for c in current_data
                if isinstance(c.get(key), (int, float))
            ]

            if not ref_values or not cur_values:
                continue

            ref_mean = sum(ref_values) / len(ref_values)
            cur_mean = sum(cur_values) / len(cur_values)

            ref_std = _std(ref_values, ref_mean)
            if ref_std < 1e-9:
                continue

            shift = abs(cur_mean - ref_mean) / ref_std
            total_drift += shift

            if shift > (1.0 / DRIFT_THRESHOLD):
                drifted.append(key)

        n_keys = max(len(numeric_keys), 1)
        avg_drift = total_drift / n_keys

        return DriftResult(
            has_drift=len(drifted) > 0,
            drifted_columns=drifted,
            drift_score=round(avg_drift, 4),
        )

    @staticmethod
    def collect_session_data(state: DepositionState) -> dict:
        """Extract flat metrics dict from a completed session state.

        Args:
            state: Completed deposition state.

        Returns:
            Flat dict suitable for drift monitoring dataframes.
        """
        scores = state.get("scores") or {}
        transcript = state.get("transcript", [])
        consistency_flags = state.get("consistency_flags", [])

        objection_count = sum(
            1 for entry in transcript if entry.get("speaker") == "counsel"
        )

        return {
            "turn_count": state.get("turn_count", 0),
            "objection_count": objection_count,
            "consistency_flag_count": len(consistency_flags),
            "score_clarity": scores.get("question_clarity", 0.0),
            "score_evidence": scores.get("evidence_extraction", 0.0),
            "score_objection_handling": scores.get("objection_handling", 0.0),
            "score_witness_control": scores.get("witness_control", 0.0),
            "score_overall": scores.get("overall", 0.0),
            "persona_id": state.get("persona_id", "unknown"),
        }


def _extract_numeric_keys(sample: dict) -> list[str]:
    """Extract keys with numeric values from a sample dict."""
    return [k for k, v in sample.items() if isinstance(v, (int, float))]


def _std(values: list[float], mean: float) -> float:
    """Compute population standard deviation."""
    if len(values) < 2:
        return 0.0
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return variance**0.5
