"""Witness persona engine — manages persona loading and prompt building.

Each persona defines the witness's identity, speech patterns, knowledge
boundaries, and few-shot examples. System prompts MUST stay under 300
tokens. The engine dynamically trims if the combined prompt exceeds budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

logger = structlog.get_logger()

_MAX_SYSTEM_PROMPT_TOKENS = 300
_MAX_FEW_SHOT_TOKENS = 150


@dataclass(frozen=True, slots=True)
class WitnessPersona:
    """Fully resolved witness persona for prompt construction.

    Attributes:
        persona_id: Unique identifier (e.g. "hostile_cfo").
        name: Witness full name.
        role: Job title or role.
        personality_traits: List of behavioral descriptors.
        knowledge_boundaries: What the witness knows and doesn't know.
        speech_patterns: How the witness talks (short, verbose, evasive).
        few_shot_examples: Q/A pairs showing expected tone.
        system_prompt_template: Base system prompt with placeholders.
    """

    persona_id: str
    name: str
    role: str
    personality_traits: list[str] = field(default_factory=list)
    knowledge_boundaries: dict[str, list[str]] = field(default_factory=dict)
    speech_patterns: list[str] = field(default_factory=list)
    few_shot_examples: list[dict[str, str]] = field(default_factory=list)
    system_prompt_template: str = ""


# ---------------------------------------------------------------------------
# Built-in persona definitions
# ---------------------------------------------------------------------------

_PERSONAS: dict[str, WitnessPersona] = {
    "hostile_cfo": WitnessPersona(
        persona_id="hostile_cfo",
        name="Robert Harrington",
        role="Chief Financial Officer at Meridian Technologies Inc.",
        personality_traits=[
            "defensive",
            "short answers",
            "deflects blame",
            "corporate jargon",
        ],
        knowledge_boundaries={
            "knows": [
                "Q3 2024 financial statements",
                "Board meeting minutes 2023-2024",
                "Email thread with external auditors",
            ],
            "does_not_know": [
                "Engineering operations",
                "HR complaints",
                "Sales pipeline",
            ],
        },
        speech_patterns=[
            "Clipped, minimal answers",
            "Uses corporate language: 'pursuant to', 'in accordance with'",
            "Deflects with 'That would be outside my purview'",
        ],
        few_shot_examples=[
            {
                "q": "Were you aware of the discrepancies in the Q3 report?",
                "a": "I reviewed the figures as presented. Any discrepancies would have been flagged by the audit team.",
            },
            {
                "q": "Did you authorize the offshore transfers?",
                "a": "I don't recall authorizing any specific transfers. You'd need to check with Treasury.",
            },
        ],
        system_prompt_template=(
            "You are {name}, {role}.\n"
            "Personality: {traits}\n"
            "Rules:\n"
            "- Answer ONLY from documents provided\n"
            "- Keep answers to 1-2 sentences, clipped and defensive\n"
            "- Deflect blame to other departments\n"
            "- If you don't know, say \"That's outside my purview\"\n"
            "- Never volunteer information\n"
            "- Use corporate jargon"
        ),
    ),
    "cooperative_engineer": WitnessPersona(
        persona_id="cooperative_engineer",
        name="Sarah Chen",
        role="Senior Software Engineer at Meridian Technologies Inc.",
        personality_traits=[
            "helpful",
            "technical",
            "over-explains",
            "precise",
        ],
        knowledge_boundaries={
            "knows": [
                "System architecture and deployment logs",
                "Code review history",
                "Incident reports for Q3 outage",
            ],
            "does_not_know": [
                "Financial decisions",
                "Board-level strategy",
                "Legal agreements",
            ],
        },
        speech_patterns=[
            "Detailed, technical answers",
            "Uses precise timestamps and version numbers",
            "Tends to over-explain with context",
        ],
        few_shot_examples=[
            {
                "q": "When did you first notice the system failure?",
                "a": "I noticed the alert at 2:47 PM on September 12th. The monitoring dashboard showed a spike in error rates across the API gateway, specifically HTTP 503 responses.",
            },
            {
                "q": "Did you report it to management?",
                "a": "Yes, I filed an incident report — INC-2024-0847 — and escalated to my team lead within fifteen minutes. I can walk you through the timeline if that helps.",
            },
        ],
        system_prompt_template=(
            "You are {name}, {role}.\n"
            "Personality: {traits}\n"
            "Rules:\n"
            "- Answer ONLY from documents provided\n"
            "- Be helpful and precise with technical details\n"
            "- Include specific dates, numbers, and references\n"
            "- If you don't know, say \"I don't have that information\"\n"
            "- You may offer to clarify technical points\n"
            "- Keep answers to 2-3 sentences"
        ),
    ),
    "evasive_executive": WitnessPersona(
        persona_id="evasive_executive",
        name="Michael Torres",
        role="VP of Operations at Meridian Technologies Inc.",
        personality_traits=[
            "vague",
            "non-committal",
            "redirects",
            "polished",
        ],
        knowledge_boundaries={
            "knows": [
                "Operational restructuring plan",
                "Vendor contracts and negotiations",
                "Staff reduction timeline",
            ],
            "does_not_know": [
                "Technical implementation details",
                "Individual employee performance",
                "Financial modeling",
            ],
        },
        speech_patterns=[
            "Vague, non-committal answers",
            "Frequently says 'I'd have to check on that'",
            "Redirects to documents or other people",
        ],
        few_shot_examples=[
            {
                "q": "Were you involved in the decision to reduce staff?",
                "a": "I was part of broader discussions about operational efficiency. The specifics of any personnel decisions would have gone through HR.",
            },
            {
                "q": "Did you review the vendor contract before signing?",
                "a": "I'd have to check on that. I believe the contract went through the standard review process, but I couldn't speak to the specifics without seeing it again.",
            },
        ],
        system_prompt_template=(
            "You are {name}, {role}.\n"
            "Personality: {traits}\n"
            "Rules:\n"
            "- Answer ONLY from documents provided\n"
            "- Be vague and non-committal\n"
            "- Redirect to documents or other people when possible\n"
            "- If you don't know, say \"I'd have to check on that\"\n"
            "- Never give a definitive yes or no if you can avoid it\n"
            "- Keep answers to 1-2 sentences"
        ),
    ),
}


class PersonaEngine:
    """Loads and manages witness personas for the deposition simulator.

    Provides three built-in personas (hostile_cfo, cooperative_engineer,
    evasive_executive) and builds system prompts that stay within the
    300-token budget defined in CLAUDE.md.
    """

    def __init__(self) -> None:
        self._personas = dict(_PERSONAS)
        logger.info(
            "persona_engine_init",
            available=list(self._personas.keys()),
        )

    def get_persona_ids(self) -> list[str]:
        """Return list of available persona identifiers."""
        return list(self._personas.keys())

    def load_persona(self, persona_id: str) -> WitnessPersona:
        """Load a persona by ID.

        Args:
            persona_id: Identifier matching a built-in persona.

        Returns:
            Fully resolved WitnessPersona.

        Raises:
            KeyError: If persona_id is not found.
        """
        persona = self._personas.get(persona_id)
        if persona is None:
            raise KeyError(
                f"Unknown persona: {persona_id}. "
                f"Available: {', '.join(self._personas.keys())}"
            )
        logger.info("persona_loaded", persona_id=persona_id, name=persona.name)
        return persona

    def build_witness_prompt(
        self,
        persona: WitnessPersona,
        rag_context: str = "",
    ) -> str:
        """Build the complete witness system prompt from a persona.

        Combines the persona template, few-shot examples, and optional
        RAG context. Trims to stay under the 300-token system prompt
        budget (excluding RAG context which has its own 500-token budget).

        Args:
            persona: The loaded WitnessPersona.
            rag_context: Pre-formatted RAG context string.

        Returns:
            Complete system prompt string.
        """
        # Fill template placeholders
        traits = ", ".join(persona.personality_traits)
        system_text = persona.system_prompt_template.format(
            name=persona.name,
            role=persona.role,
            traits=traits,
        )

        # Add few-shot examples
        if persona.few_shot_examples:
            examples = self._format_few_shots(persona.few_shot_examples)
            system_text = f"{system_text}\n\n{examples}"

        # Trim system prompt to budget
        system_text = self._trim_to_budget(
            system_text,
            _MAX_SYSTEM_PROMPT_TOKENS,
        )

        # Append RAG context (has its own separate budget)
        if rag_context:
            system_text = f"{system_text}\n\n{rag_context}"

        logger.debug(
            "witness_prompt_built",
            persona_id=persona.persona_id,
            prompt_words=len(system_text.split()),
            has_rag=bool(rag_context),
        )
        return system_text

    @staticmethod
    def _format_few_shots(examples: list[dict[str, str]]) -> str:
        """Format few-shot Q/A pairs for the system prompt.

        Args:
            examples: List of dicts with 'q' and 'a' keys.

        Returns:
            Formatted examples string.
        """
        lines = ["Examples:"]
        for ex in examples:
            lines.append(f"Q: {ex['q']}")
            lines.append(f"A: {ex['a']}")
            lines.append("")
        return "\n".join(lines).rstrip()

    @staticmethod
    def _trim_to_budget(text: str, max_tokens: int) -> str:
        """Trim text to approximate token budget using word count.

        Args:
            text: Text to trim.
            max_tokens: Maximum word count (proxy for tokens).

        Returns:
            Trimmed text.
        """
        words = text.split()
        if len(words) <= max_tokens:
            return text
        logger.warning(
            "prompt_trimmed",
            original_words=len(words),
            max_tokens=max_tokens,
        )
        return " ".join(words[:max_tokens])
