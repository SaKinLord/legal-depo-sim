"""Opposing Counsel agent — real-time objection evaluation.

The core rule: DeBERTa decides IF there's an objection (deterministic,
<50ms on CPU). If and only if it does, the LLM generates the short
spoken objection text. If DeBERTa says no objection, no LLM call
happens — zero wasted tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import structlog
from langchain_openai import ChatOpenAI

from src.classifier.objection_model import ObjectionClassifier

logger = structlog.get_logger()

# Load counsel system prompt once at module level
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "llm" / "prompts"
_COUNSEL_PROMPT = (_PROMPTS_DIR / "counsel_objection.txt").read_text(encoding="utf-8")


@dataclass(frozen=True, slots=True)
class CounselAction:
    """Result of opposing counsel's evaluation.

    Attributes:
        has_objection: Whether DeBERTa detected an objectionable question.
        objection_type: Category of objection (empty string if none).
        rule_number: FRE rule number (empty string if none).
        spoken_text: LLM-generated objection speech (empty string if none).
        confidence: DeBERTa confidence score (0.0 if no objection).
    """

    has_objection: bool
    objection_type: str = ""
    rule_number: str = ""
    spoken_text: str = ""
    confidence: float = 0.0


# Objection type → FRE rule data (static, from rules-of-evidence MCP)
_OBJECTION_RULES_DATA: dict[str, dict[str, str]] = {
    "hearsay": {
        "rule_number": "802",
        "title": "The Rule Against Hearsay",
    },
    "leading": {
        "rule_number": "611(c)",
        "title": "Leading Questions",
    },
    "relevance": {
        "rule_number": "401",
        "title": "Test for Relevant Evidence",
    },
    "speculation": {
        "rule_number": "602",
        "title": "Need for Personal Knowledge",
    },
    "foundation": {
        "rule_number": "602",
        "title": "Need for Personal Knowledge",
    },
    "compound": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
    },
    "argumentative": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
    },
    "asked_and_answered": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
    },
    "narrative": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
    },
    "assumes_facts": {
        "rule_number": "611(a)",
        "title": "Control by the Court",
    },
    "best_evidence": {
        "rule_number": "1002",
        "title": "Best Evidence Rule",
    },
}


class OpposingCounsel:
    """Opposing counsel agent that evaluates questions for rule violations.

    Uses a two-stage pipeline:
    1. DeBERTa classifier (GPU fp16, ~5-10ms) decides IF there's an objection.
    2. LLM (Qwen 2B, temp=0.2, max_tokens=60) generates spoken text
       ONLY if DeBERTa fires. No objection = no LLM call.

    Args:
        classifier: Pre-loaded ObjectionClassifier instance.
        llm: Counsel LLM preset (temp=0.2, max_tokens=60).
    """

    def __init__(
        self,
        classifier: ObjectionClassifier,
        llm: ChatOpenAI,
    ) -> None:
        self._classifier = classifier
        self._llm = llm

    async def evaluate_question(
        self,
        question: str,
        context: str = "",
    ) -> CounselAction:
        """Evaluate a user question for FRE violations.

        Args:
            question: The user's deposition question.
            context: Optional prior transcript context.

        Returns:
            CounselAction with objection details or no-objection result.
        """
        # Step 1: DeBERTa classification (<50ms, CPU)
        result = self._classifier.classify(question, context)

        if not result.should_object:
            logger.info(
                "counsel_no_objection",
                question=question[:80],
                top_label=result.objection_type,
                confidence=round(result.confidence, 4),
            )
            return CounselAction(has_objection=False)

        # Step 2: Look up FRE rule basis
        rule_data = _OBJECTION_RULES_DATA.get(
            result.objection_type,
            {"rule_number": "611(a)", "title": "Control by the Court"},
        )

        # Step 3: Generate spoken objection text via LLM
        spoken_text = await self._generate_objection_speech(
            result.objection_type,
            rule_data["rule_number"],
        )

        logger.info(
            "counsel_objection_raised",
            objection_type=result.objection_type,
            rule_number=rule_data["rule_number"],
            confidence=round(result.confidence, 4),
            spoken_text=spoken_text[:80],
        )

        return CounselAction(
            has_objection=True,
            objection_type=result.objection_type,
            rule_number=rule_data["rule_number"],
            spoken_text=spoken_text,
            confidence=result.confidence,
        )

    async def _generate_objection_speech(
        self,
        objection_type: str,
        rule_number: str,
    ) -> str:
        """Generate a brief spoken objection via the counsel LLM preset.

        The LLM only produces the spoken text — DeBERTa already decided
        that an objection is warranted. max_tokens=60, temp=0.2.

        Args:
            objection_type: Category from DeBERTa (e.g. "leading").
            rule_number: FRE rule (e.g. "611(c)").

        Returns:
            Spoken objection text.
        """
        user_prompt = (
            f"Objection type: {objection_type}\n"
            f"Rule: {rule_number}\n"
            f"Generate the spoken objection."
        )

        try:
            response = await self._llm.ainvoke(
                [
                    {"role": "system", "content": _COUNSEL_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
            )
            return response.content.strip()
        except Exception:
            logger.exception("counsel_llm_error")
            # Fallback: template-based objection (no LLM needed)
            formatted_type = objection_type.replace("_", " ")
            return (
                f"Objection, Your Honor. {formatted_type.capitalize()}, "
                f"Rule {rule_number}."
            )
