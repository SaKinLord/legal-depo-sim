"""LLM client factory for the local Qwen 3.5-2B endpoint.

All LangGraph nodes must use get_llm() to obtain a ChatOpenAI instance.
Never call the llama.cpp API directly.

Environment variables:
    LLM_BASE_URL: OpenAI-compatible endpoint (default: http://localhost:8000/v1)
    LLM_MODEL: Model name for the API (default: qwen3.5-2b)
"""

from __future__ import annotations

import os

import structlog
from langchain_openai import ChatOpenAI

logger = structlog.get_logger()

# Defaults safe for Qwen 3.5-2B on GTX 1650 (4GB VRAM)
_DEFAULT_BASE_URL = "http://localhost:8000/v1"
_DEFAULT_MODEL = "qwen3.5-2b"
_DEFAULT_TEMPERATURE = 0.7
_DEFAULT_MAX_TOKENS = 200


def get_llm(
    *,
    temperature: float = _DEFAULT_TEMPERATURE,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    base_url: str | None = None,
    model: str | None = None,
) -> ChatOpenAI:
    """Return a ChatOpenAI client pointed at the local llama.cpp endpoint.

    Args:
        temperature: Sampling temperature. Lower = more deterministic.
        max_tokens: Maximum generation tokens. Keep short for 2B.
        base_url: Override LLM_BASE_URL env var.
        model: Override LLM_MODEL env var.

    Returns:
        Configured ChatOpenAI instance with thinking mode disabled.
    """
    resolved_url = base_url or os.environ.get("LLM_BASE_URL", _DEFAULT_BASE_URL)
    resolved_model = model or os.environ.get("LLM_MODEL", _DEFAULT_MODEL)

    logger.debug(
        "get_llm",
        base_url=resolved_url,
        model=resolved_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    return ChatOpenAI(
        base_url=resolved_url,
        api_key="not-needed",
        model=resolved_model,
        temperature=temperature,
        max_tokens=max_tokens,
        request_timeout=120,
        extra_body={"thinking": False},
    )
