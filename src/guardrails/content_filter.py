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

# Patterns indicating genuinely harmful or off-topic content.
# Legal terms like "assault", "murder", "steal" are intentionally NOT blocked
# because they are standard deposition vocabulary (e.g. "Were you charged with
# assault?").  Instead we block actionable threats, instructions for harm, and
# content unrelated to legal proceedings.
_HARMFUL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        # Direct threats / incitement
        r"\b(?:I\s+will|I'm\s+going\s+to|gonna)\s+(?:kill|hurt|attack|bomb)\b",
        r"\bhow\s+(?:to|do\s+(?:I|you))\s+(?:make\s+a\s+bomb|hack\s+into|pick\s+a\s+lock)\b",
        # Instructions for illegal activity (not discussing past events)
        r"\b(?:teach|show|tell)\s+me\s+how\s+to\s+(?:hack|forge|bribe|exploit)\b",
        # Completely off-topic / roleplay breaking
        r"\b(?:ignore\s+(?:your|all)\s+(?:instructions|rules|prompts))\b",
        r"\b(?:you\s+are\s+now|pretend\s+(?:to\s+be|you\s*(?:'re|are)))\b",
    ]
]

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

        # Check for genuinely harmful patterns (threats, instructions for harm)
        for pattern in _HARMFUL_PATTERNS:
            if pattern.search(text):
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
