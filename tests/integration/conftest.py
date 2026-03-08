"""Integration test fixtures — requires live services.

All fixtures assume ``docker compose up`` has been run and that
llama-server (:8000), Weaviate (:8090), and the fine-tuned DeBERTa
classifier at ml/models/objection-classifier/ are available.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest
import yaml

# Real service endpoints — applied lazily inside fixtures (not at module
# level) so that collecting these tests doesn't pollute the env vars
# used by the unit-test suite in the parent directory.
_REAL_LLM_BASE_URL = "http://localhost:8000/v1"
_REAL_LLM_MODEL = "qwen3.5-4b"


def _apply_live_env() -> dict[str, str | None]:
    """Override LLM env vars for live services; return originals to restore."""
    originals = {
        "LLM_BASE_URL": os.environ.get("LLM_BASE_URL"),
        "LLM_MODEL": os.environ.get("LLM_MODEL"),
    }
    os.environ["LLM_BASE_URL"] = _REAL_LLM_BASE_URL
    os.environ["LLM_MODEL"] = _REAL_LLM_MODEL
    return originals


def _restore_env(originals: dict[str, str | None]) -> None:
    """Restore env vars to their previous values."""
    for key, val in originals.items():
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def require_services() -> None:
    """Skip all integration tests if live services are not reachable.

    Checks llama-server (:8000), Weaviate (:8090), and the fine-tuned
    classifier model directory before any test runs.
    """
    checks = {
        "llama-server": f"{_REAL_LLM_BASE_URL.rsplit('/v1', 1)[0]}/health",
        "weaviate": "http://localhost:8090/v1/.well-known/ready",
    }
    with httpx.Client(timeout=5.0) as client:
        for name, url in checks.items():
            try:
                resp = client.get(url)
                resp.raise_for_status()
            except Exception as exc:
                pytest.skip(
                    f"Integration tests require live services. "
                    f"{name} not reachable at {url}: {exc}"
                )

    model_dir = Path("ml/models/objection-classifier")
    if not (model_dir / "config.json").exists():
        pytest.skip(
            f"Fine-tuned classifier not found at {model_dir}. "
            "Run ml/train_objection_classifier.py first."
        )


@pytest.fixture(scope="session")
def integration_questions() -> dict[str, list[str]]:
    """Load test question sets from the YAML scenario file."""
    yaml_path = (
        Path(__file__).resolve().parent.parent.parent
        / "mock_scenarios"
        / "integration_questions.yaml"
    )
    with open(yaml_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def live_classifier():
    """Load the fine-tuned DeBERTa classifier on GPU once per session."""
    originals = _apply_live_env()
    try:
        from src.classifier.objection_model import ObjectionClassifier

        return ObjectionClassifier()
    finally:
        _restore_env(originals)


# ---------------------------------------------------------------------------
# Function-scoped fixtures
# ---------------------------------------------------------------------------


def _reset_node_singletons() -> None:
    """Reset lazy singletons in src.graph.nodes to force fresh instances."""
    import src.graph.nodes as nodes_mod

    nodes_mod._classifier = None
    nodes_mod._counsel = None
    nodes_mod._vector_store = None
    nodes_mod._mentor = None
    nodes_mod._persona_engine = None
    nodes_mod._consistency_checker = None
    nodes_mod._pii_scrubber = None
    nodes_mod._content_filter = None


@pytest.fixture()
async def live_client():
    """Async HTTP client against the FastAPI app with live backend services.

    Uses httpx ASGITransport so no separate uvicorn process is needed.
    All downstream calls (LLM, classifier, Weaviate) hit real services.
    Each test gets a fresh SessionManager to avoid session conflicts.
    """
    originals = _apply_live_env()
    _reset_node_singletons()

    from src.api.main import app
    from src.api.session_manager import SessionManager
    from src.voice.config import load_voice_config

    app.state.session_manager = SessionManager()
    app.state.voice_config = load_voice_config()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://test",
        timeout=120.0,
    ) as client:
        yield client

    # Clean up vector store connection if it was opened
    import src.graph.nodes as nodes_mod

    if nodes_mod._vector_store is not None:
        try:
            await nodes_mod._vector_store.close()
        except Exception:
            pass
    _reset_node_singletons()
    _restore_env(originals)
