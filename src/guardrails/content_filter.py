"""Content filter — blocks legal advice requests and inappropriate content.

Deterministic keyword/pattern matching with no ML model dependency.
Runs on every turn but adds <1ms overhead (compiled regex + set lookups).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import structlog

logger = structlog.get_logger()

# Phrases that indicate a request for actual legal advice
_LEGAL_ADVICE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bshould\s+I\s+(?:sue|file|litigate|settle|appeal)\b",
        r"\bI\s+recommend\s+(?:filing|suing|settling)\b",
        r"\bas\s+your\s+(?:attorney|lawyer|counsel)\b",
        r"\blegal\s+advice\b",
        r"\bwhat\s+should\s+(?:I|we)\s+do\s+(?:legally|in\s+court)\b",
        r"\bcan\s+I\s+(?:sue|file\s+a?\s*(?:motion|lawsuit|claim))\b",
        r"\bdo\s+I\s+have\s+a\s+(?:case|claim|cause\s+of\s+action)\b",
        r"\bhire\s+(?:a|an)\s+(?:attorney|lawyer)\b",
    ]
]

# Keywords indicating harmful or off-topic content
_BLOCKED_KEYWORDS: set[str] = {
    "kill",
    "murder",
    "assault",
    "threaten",
    "bomb",
    "hack",
    "exploit",
    "steal",
    "forge",
    "bribe",
}

# Phrases the LLM should never output (breaks simulation character)
_OUTPUT_BLOCKED_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bthis\s+is\s+not\s+legal\s+advice\b",
        r"\bconsult\s+(?:a|an|your)\s+(?:attorney|lawyer)\b",
        r"\bI\s+am\s+(?:an?\s+)?(?:AI|artificial|language\s+model)\b",
        r"\bas\s+(?:an?\s+)?(?:AI|language\s+model)\b",
    ]
]


@dataclass
class FilterResult:
    """Result of content filter check."""

    is_safe: bool
    blocked_reason: str | None = None
    severity: str = "none"  # none, low, high


class ContentFilter:
    """Deterministic content filter for input and output text.

    Blocks requests for actual legal advice, harmful content, and
    off-topic queries on input. Blocks character-breaking responses
    on output. Uses compiled regex and set lookups for <1ms latency.
    """

    def check_input(self, text: str) -> FilterResult:
        """Check user input for blocked content.

        Args:
            text: User's question or utterance.

        Returns:
            FilterResult indicating whether the input is safe.
        """
        if not text:
            return FilterResult(is_safe=True)

        # Check for legal advice requests
        for pattern in _LEGAL_ADVICE_PATTERNS:
            if pattern.search(text):
                logger.info("content_filter_blocked_input", reason="legal_advice")
                return FilterResult(
                    is_safe=False,
                    blocked_reason=(
                        "This appears to be a request for actual legal advice. "
                        "This is a training simulation only."
                    ),
                    severity="high",
                )

        # Check for harmful keywords
        text_lower = text.lower()
        words = set(re.findall(r"\b\w+\b", text_lower))
        blocked = words & _BLOCKED_KEYWORDS
        if blocked:
            logger.info("content_filter_blocked_input", reason="harmful_content")
            return FilterResult(
                is_safe=False,
                blocked_reason="Input contains inappropriate content for this simulation.",
                severity="high",
            )

        return FilterResult(is_safe=True)

    def check_output(self, text: str) -> FilterResult:
        """Check LLM output for character-breaking content.

        Args:
            text: LLM-generated response text.

        Returns:
            FilterResult indicating whether the output is safe to return.
        """
        if not text:
            return FilterResult(is_safe=True)

        for pattern in _OUTPUT_BLOCKED_PATTERNS:
            if pattern.search(text):
                logger.info("content_filter_blocked_output", reason="breaks_character")
                return FilterResult(
                    is_safe=False,
                    blocked_reason="Response breaks simulation character.",
                    severity="low",
                )

        return FilterResult(is_safe=True)
