"""Mentor agent — post-session structured feedback and scoring.

The DepositionMentor reads the full session transcript, consistency flags,
and objection history, then calls the mentor LLM preset (temp=0.3,
max_tokens=512) to produce structured JSON feedback. Scoring rubric data
is injected into the prompt to calibrate the model's scoring output.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import structlog
from langchain_openai import ChatOpenAI

from src.graph.state import DepositionState

logger = structlog.get_logger()

_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "llm" / "prompts" / "mentor_feedback.txt"
)

# Default rubric data injected into the prompt
_DEFAULT_RUBRIC = {
    "clarity": "Clear, non-compound questions; avoids ambiguity",
    "strategy": "Logical question sequence building toward key admissions",
    "professionalism": "Proper courtroom demeanor, handles objections well",
    "evidence_use": "References exhibits, ties questions to documents",
}

_FALLBACK_SCORES = {
    "clarity": 5,
    "strategy": 5,
    "professionalism": 5,
    "evidence_use": 5,
    "overall": 5,
}


@dataclass
class MentorFeedback:
    """Structured feedback from the mentor agent."""

    scores: dict[str, int]
    strengths: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    consistency_notes: list[str] = field(default_factory=list)
    raw_json: str = ""


class DepositionMentor:
    """Post-session mentor that evaluates the student's questioning technique."""

    def __init__(
        self,
        llm: ChatOpenAI,
        scoring_rubric_data: dict[str, str] | None = None,
    ) -> None:
        """Initialise the mentor with an LLM and optional scoring rubric.

        Args:
            llm: Mentor LLM preset (temp=0.3, max_tokens=512).
            scoring_rubric_data: Dict mapping score dimensions to criteria
                descriptions. Defaults to built-in rubric.
        """
        self._llm = llm
        self._rubric = scoring_rubric_data or _DEFAULT_RUBRIC
        self._system_prompt = _load_system_prompt()

    async def generate_feedback(
        self,
        state: DepositionState,
    ) -> MentorFeedback:
        """Analyse the deposition and produce structured feedback.

        Reads transcript, consistency_flags, and objection history from
        state. Calls the mentor LLM with a structured prompt requesting
        JSON output. Falls back to default scores on parse failure.

        Args:
            state: Full deposition state at session end.

        Returns:
            MentorFeedback with scores, strengths, improvements, and
            consistency notes.
        """
        transcript = state.get("transcript", [])
        consistency_flags = state.get("consistency_flags", [])

        user_prompt = self._build_user_prompt(transcript, consistency_flags)

        logger.info(
            "mentor_generate_feedback",
            transcript_turns=len(transcript),
            consistency_flags=len(consistency_flags),
        )

        try:
            response = await self._llm.ainvoke(
                [
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
            raw = response.content
        except Exception:
            logger.exception("mentor_llm_error")
            return MentorFeedback(
                scores=dict(_FALLBACK_SCORES),
                improvements=["LLM call failed — scores are defaults"],
                raw_json="",
            )

        return self._parse_feedback(raw, consistency_flags)

    def _build_user_prompt(
        self,
        transcript: list[dict],
        consistency_flags: list[dict],
    ) -> str:
        """Build the user message summarising the session for scoring.

        Args:
            transcript: Full session transcript entries.
            consistency_flags: Consistency checker flags.

        Returns:
            Concise prompt with transcript summary and rubric.
        """
        # Summarise transcript (keep under token budget)
        lines: list[str] = []
        for entry in transcript[-20:]:  # last 20 turns max
            speaker = entry.get("speaker", "?")
            text = entry.get("text", "")[:150]
            objection = entry.get("objection")
            if objection:
                lines.append(
                    f"[{speaker}] {text} (objection: {objection.get('type', '')})"
                )
            else:
                lines.append(f"[{speaker}] {text}")

        transcript_text = "\n".join(lines)

        # Rubric reference
        rubric_text = "\n".join(
            f"- {dim}: {desc}" for dim, desc in self._rubric.items()
        )

        # Consistency flags
        flags_text = ""
        if consistency_flags:
            flag_lines = []
            for flag in consistency_flags[:5]:  # cap at 5
                flag_lines.append(
                    f"- Turn {flag.get('turn', '?')}: score={flag.get('score', '?')}"
                )
            flags_text = "\nConsistency issues detected:\n" + "\n".join(flag_lines)

        return (
            f"Transcript:\n{transcript_text}\n\n"
            f"Scoring rubric:\n{rubric_text}"
            f"{flags_text}\n\n"
            "Respond with JSON only."
        )

    def _parse_feedback(
        self,
        raw: str,
        consistency_flags: list[dict],
    ) -> MentorFeedback:
        """Parse LLM JSON response into MentorFeedback.

        Falls back to default scores if JSON is malformed.

        Args:
            raw: Raw LLM response text.
            consistency_flags: Flags to include in consistency_notes.

        Returns:
            Parsed MentorFeedback instance.
        """
        # Extract JSON from response (handle markdown fences)
        json_str = raw.strip()
        json_match = re.search(r"\{.*\}", json_str, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)

        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError):
            logger.warning("mentor_json_parse_failed", raw=raw[:200])
            return MentorFeedback(
                scores=dict(_FALLBACK_SCORES),
                improvements=["Failed to parse mentor response"],
                raw_json=raw,
            )

        # Extract scores with validation
        scores: dict[str, int] = {}
        for key in (
            "clarity",
            "strategy",
            "professionalism",
            "evidence_use",
            "overall",
        ):
            val = data.get(key, 5)
            scores[key] = (
                max(1, min(10, int(val))) if isinstance(val, (int, float)) else 5
            )

        # Ensure overall is present
        if "overall" not in data:
            scores["overall"] = round(
                sum(scores[k] for k in scores if k != "overall") / 4
            )

        strengths = data.get("strengths", [])
        if not isinstance(strengths, list):
            strengths = [str(strengths)] if strengths else []

        improvements = data.get("improvements", [])
        if not isinstance(improvements, list):
            improvements = [str(improvements)] if improvements else []

        # Build consistency notes from flags
        consistency_notes = data.get("consistency_notes", [])
        if not isinstance(consistency_notes, list):
            consistency_notes = []
        for flag in consistency_flags:
            note = (
                f"Turn {flag.get('turn', '?')}: possible contradiction "
                f"(similarity={flag.get('score', '?')})"
            )
            consistency_notes.append(note)

        logger.info("mentor_feedback_parsed", scores=scores)

        return MentorFeedback(
            scores=scores,
            strengths=[str(s) for s in strengths[:5]],
            improvements=[str(s) for s in improvements[:5]],
            consistency_notes=[str(n) for n in consistency_notes[:5]],
            raw_json=raw,
        )


def _load_system_prompt() -> str:
    """Load the mentor system prompt from disk."""
    try:
        return _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        logger.warning("mentor_prompt_not_found", path=str(_PROMPT_PATH))
        return (
            "You are a litigation mentor. Evaluate the deposition transcript. "
            "Respond with JSON: {clarity, strategy, professionalism, "
            "evidence_use, overall (1-10), strengths: [], improvements: []}"
        )
