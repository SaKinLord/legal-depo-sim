"""PII scrubber — regex-based detection and redaction of personal information.

Runs on ALL text before it reaches the LLM (input sanitization) and on
LLM output before returning to the user (output sanitization). Pure
Python with no ML model dependency for <1ms overhead per call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import structlog

from src.guardrails.config import PII_LOG_DETECTIONS

logger = structlog.get_logger()

# Compiled regex patterns for each PII type
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # SSN: 123-45-6789 or 123456789
    ("SSN", re.compile(r"\b\d{3}-?\d{2}-?\d{4}\b")),
    # Email
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
    # Phone: (555) 123-4567, 555-123-4567, 555.123.4567, +1-555-123-4567
    ("PHONE", re.compile(r"(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    # Case numbers: e.g., Case No. 2024-CV-12345, No. 24-1234
    (
        "CASE_NO",
        re.compile(
            r"\b(?:Case\s+)?No\.?\s*\d{2,4}[-\s]?[A-Z]{1,3}[-\s]?\d{3,6}\b",
            re.IGNORECASE,
        ),
    ),
    # Street addresses: 123 Main St, 456 Oak Avenue, etc.
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+"
            r"(?:St(?:reet)?|Ave(?:nue)?|Blvd|Boulevard|Dr(?:ive)?|"
            r"Ln|Lane|Rd|Road|Way|Ct|Court|Pl(?:ace)?|Pkwy|Cir(?:cle)?)"
            r"\.?\b",
            re.IGNORECASE,
        ),
    ),
]

# Replacement tokens
_REPLACEMENTS: dict[str, str] = {
    "SSN": "[SSN]",
    "EMAIL": "[EMAIL]",
    "PHONE": "[PHONE]",
    "CASE_NO": "[CASE_NO]",
    "ADDRESS": "[ADDRESS]",
    "NAME": "[NAME]",
}


@dataclass
class ScrubResult:
    """Result of PII scrubbing."""

    cleaned_text: str
    pii_found: list[dict] = field(default_factory=list)
    was_modified: bool = False


class PIIScrubber:
    """Regex-based PII detection and redaction.

    Detects SSNs, emails, phone numbers, case numbers, and addresses
    using compiled regex patterns. No ML model — pure pattern matching
    for deterministic, sub-millisecond performance.
    """

    def scrub(self, text: str) -> ScrubResult:
        """Detect and redact PII from text.

        Args:
            text: Input text to scrub.

        Returns:
            ScrubResult with cleaned text and metadata about detections.
        """
        if not text:
            return ScrubResult(cleaned_text=text)

        cleaned = text
        found: list[dict] = []

        for pii_type, pattern in _PATTERNS:
            matches = list(pattern.finditer(cleaned))
            for match in reversed(matches):  # Reverse to preserve positions
                found.append(
                    {
                        "type": pii_type,
                        "start": match.start(),
                        "end": match.end(),
                    }
                )
                replacement = _REPLACEMENTS.get(pii_type, "[REDACTED]")
                cleaned = (
                    cleaned[: match.start()] + replacement + cleaned[match.end() :]
                )

        was_modified = len(found) > 0

        if was_modified and PII_LOG_DETECTIONS:
            logger.info(
                "pii_detected",
                count=len(found),
                types=[f["type"] for f in found],
            )

        return ScrubResult(
            cleaned_text=cleaned,
            pii_found=found,
            was_modified=was_modified,
        )
