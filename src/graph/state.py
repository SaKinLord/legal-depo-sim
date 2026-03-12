"""Deposition session state schema for LangGraph.

Defines the central DepositionState TypedDict that every graph node
reads from and writes partial updates to. List fields use operator.add
as a reducer so nodes can append entries without replacing the full list.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict


class PersonaConfig(TypedDict):
    """Witness persona configuration loaded from YAML scenario files."""

    name: str
    title: str
    company: str
    demeanor: str
    system_prompt: str


class ObjectionDetail(TypedDict, total=False):
    """Details attached to an objection raised by opposing counsel."""

    type: str
    rule: str
    confidence: float


class TranscriptEntry(TypedDict, total=False):
    """Single turn in the deposition transcript.

    Attributes:
        speaker: Who produced this utterance.
        text: The spoken text content.
        timestamp: ISO-8601 UTC timestamp.
        docs_cited: Exhibit IDs referenced in this turn.
        objection: Present only when speaker is counsel.
    """

    speaker: Literal["user", "witness", "counsel", "mentor"]
    text: str
    timestamp: str
    docs_cited: list[str]
    objection: ObjectionDetail


class DocChunk(TypedDict, total=False):
    """Document chunk for storage and retrieval.

    Core fields (exhibit_id, text) are always present in practice.
    relevance_score is populated during vector search. Metadata fields
    (source_doc, chunk_index, page_number) are set during chunking.
    """

    exhibit_id: str
    text: str
    relevance_score: float
    source_doc: str
    chunk_index: int
    page_number: int


class MentorFeedback(TypedDict, total=False):
    """Structured post-session feedback from the Mentor agent."""

    summary: str
    improvements: list[str]
    strengths: list[str]
    consistency_notes: list[str]


class Scores(TypedDict):
    """Scoring dimensions for deposition performance.

    All values are floats in the range 0.0 - 10.0.
    """

    question_clarity: float
    evidence_extraction: float
    objection_handling: float
    witness_control: float
    overall: float


class DepositionState(TypedDict, total=False):
    """Central state for the deposition LangGraph.

    Every node receives this state and returns a partial dict of updates.
    Scalar fields are overwritten; list fields annotated with operator.add
    accumulate entries across turns.

    See docs/architecture.md for the full schema reference.
    """

    # --- Session ---
    session_id: str
    case_id: str
    persona_id: str
    witness_persona: PersonaConfig
    difficulty: Literal["junior", "mid", "senior"]

    # --- Live transcript (accumulates via operator.add) ---
    transcript: Annotated[list[TranscriptEntry], operator.add]

    # --- Turn context ---
    current_speaker: Literal["user", "witness", "counsel"]
    is_objection_pending: bool
    objection_ruling: Literal["sustained", "overruled"] | None
    objection_detail: ObjectionDetail | None

    # --- Document context ---
    retrieved_docs: list[DocChunk]
    rag_chunks: list[DocChunk]
    cited_exhibits: Annotated[list[str], operator.add]

    # --- Consistency (populated by consistency_check node) ---
    consistency_flags: Annotated[list[dict], operator.add]

    # --- Scoring (populated post-session by Mentor agent) ---
    mentor_feedback: MentorFeedback | None
    scores: Scores | None

    # --- Control ---
    turn_count: int
    max_turns: int
    session_status: Literal["active", "paused", "complete", "error"]
