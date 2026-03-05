"""Per-agent LLM presets for Qwen 3.5-0.8B.

Token budgets and temperatures are tuned to what the 0.8B model
can reliably produce for each agent role. See CLAUDE.md for rationale.

Usage in graph nodes:
    from src.llm.config import get_witness_llm, get_mentor_llm

    llm = get_witness_llm()
    response = await llm.ainvoke(messages)
"""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.llm.client import get_llm


def get_witness_llm() -> ChatOpenAI:
    """LLM preset for the Witness agent.

    Short, in-character answers grounded in retrieved documents.
    - temperature=0.7 for natural variation in speech
    - max_tokens=200 to enforce concise 1-3 sentence answers
    """
    return get_llm(temperature=0.7, max_tokens=200)


def get_counsel_llm() -> ChatOpenAI:
    """LLM preset for Opposing Counsel speech generation.

    Generates the spoken objection text AFTER the DeBERTa classifier
    has already decided to object. Never used for classification.
    - temperature=0.2 for consistent, formulaic objection phrasing
    - max_tokens=60 since objections are short ("Objection, leading!")
    """
    return get_llm(temperature=0.2, max_tokens=60)


def get_mentor_llm() -> ChatOpenAI:
    """LLM preset for the Mentor agent.

    Structured JSON feedback with field-by-field prompting.
    - temperature=0.3 for consistent scoring with slight variation
    - max_tokens=512 to accommodate structured feedback output
    """
    return get_llm(temperature=0.3, max_tokens=512)
