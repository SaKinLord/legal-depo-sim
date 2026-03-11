"""Phase 6 tests — documentation, CI/CD, Docker, and phantom tech audit.

Validates that all Phase 6 deliverables exist and that no references
to non-existent technologies remain in the source code.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestDocumentation:
    """Verify all documentation files exist and are well-formed."""

    @pytest.fixture()
    def readme_content(self) -> str:
        """Read README.md once and share across tests."""
        readme = PROJECT_ROOT / "README.md"
        assert readme.exists(), "README.md not found at project root"
        return readme.read_text(encoding="utf-8")

    def test_readme_exists(self, readme_content: str) -> None:
        """README.md exists at project root and is non-empty."""
        assert len(readme_content) > 100, "README.md is too short to be useful"

    def test_readme_no_phantom_tech(self, readme_content: str) -> None:
        """README.md does not reference technologies that don't exist in this project."""
        content = readme_content.lower()
        for term in ["postgresql", "redis", "next.js", "nextjs", "fly.io", "vercel"]:
            assert term not in content, (
                f"README.md contains reference to '{term}' which is not part of this project"
            )

    def test_architecture_diagram_in_readme(self, readme_content: str) -> None:
        """Mermaid architecture diagram is inline in README.md."""
        assert "```mermaid" in readme_content, (
            "README.md should contain an inline mermaid diagram"
        )

    @pytest.mark.skipif(
        not (PROJECT_ROOT / "docs").exists(),
        reason="docs/ is local-only, not committed to repo",
    )
    def test_api_reference_exists(self) -> None:
        """API reference documentation exists in docs/."""
        api_ref = PROJECT_ROOT / "docs" / "api-reference.md"
        assert api_ref.exists(), "docs/api-reference.md not found"
        content = api_ref.read_text(encoding="utf-8")
        assert "/session/start" in content, (
            "API reference should document /session/start"
        )
        assert "WebSocket" in content, (
            "API reference should document WebSocket protocol"
        )


class TestDemoScripts:
    """Verify demo scripts exist and are importable."""

    def test_demo_script_exists(self) -> None:
        """scripts/demo.py exists for live demos."""
        demo = PROJECT_ROOT / "scripts" / "demo.py"
        assert demo.exists(), "scripts/demo.py not found"
        content = demo.read_text(encoding="utf-8")
        assert "def main" in content, "demo.py should have a main() function"

    def test_demo_no_llm_exists(self) -> None:
        """scripts/demo_no_llm.py exists for mock demos without GPU."""
        demo = PROJECT_ROOT / "scripts" / "demo_no_llm.py"
        assert demo.exists(), "scripts/demo_no_llm.py not found"
        content = demo.read_text(encoding="utf-8")
        assert "def main" in content, "demo_no_llm.py should have a main() function"
        assert "MOCK_" in content, "demo_no_llm.py should use mock data"


class TestCICD:
    """Verify CI/CD configuration exists."""

    def test_ci_workflow_exists(self) -> None:
        """GitHub Actions CI workflow exists."""
        ci = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
        assert ci.exists(), ".github/workflows/ci.yml not found"
        content = ci.read_text(encoding="utf-8")
        assert "ruff" in content, "CI should run ruff linter"
        assert "pytest" in content, "CI should run pytest"


class TestDocker:
    """Verify Docker configuration exists at project root."""

    def test_docker_compose_exists(self) -> None:
        """docker-compose.yml exists at project root."""
        compose = PROJECT_ROOT / "docker-compose.yml"
        assert compose.exists(), "docker-compose.yml not found at project root"
        content = compose.read_text(encoding="utf-8")
        assert "api:" in content, "docker-compose.yml should define api service"
        assert "weaviate:" in content, (
            "docker-compose.yml should define weaviate service"
        )


class TestProjectConfig:
    """Verify project configuration completeness."""

    def test_env_example_complete(self) -> None:
        """'.env.example contains all required environment variables."""
        env_example = PROJECT_ROOT / ".env.example"
        assert env_example.exists(), ".env.example not found"
        content = env_example.read_text(encoding="utf-8")
        required_vars = [
            "LLM_BASE_URL",
            "LLM_MODEL",
            "API_HOST",
            "API_PORT",
            "DEEPGRAM_API_KEY",
            "ELEVENLABS_API_KEY",
            "MLFLOW_TRACKING_URI",
        ]
        for var in required_vars:
            assert var in content, f".env.example missing required variable: {var}"

    def test_license_not_empty(self) -> None:
        """LICENSE file exists and has content."""
        license_file = PROJECT_ROOT / "LICENSE"
        assert license_file.exists(), "LICENSE file not found"
        content = license_file.read_text(encoding="utf-8")
        assert len(content) > 50, "LICENSE file appears empty or too short"
        assert "MIT" in content, "LICENSE should be MIT"


class TestCodeQuality:
    """Verify code quality standards across the project."""

    def test_all_packages_have_init(self) -> None:
        """Every directory under src/ with .py files has an __init__.py."""
        src_dir = PROJECT_ROOT / "src"
        missing: list[str] = []
        for directory in src_dir.rglob("*"):
            if not directory.is_dir():
                continue
            py_files = list(directory.glob("*.py"))
            if not py_files:
                continue
            init_file = directory / "__init__.py"
            if not init_file.exists():
                rel = directory.relative_to(PROJECT_ROOT)
                missing.append(str(rel))
        assert not missing, f"Directories missing __init__.py: {missing}"

    def test_no_phantom_tech_in_source(self) -> None:
        """No references to PostgreSQL, Redis, or Next.js in Python source files under src/."""
        phantom_pattern = re.compile(
            r"\b(postgres(?:ql)?|psycopg|asyncpg|sqlalchemy|DATABASE_URL"
            r"|redis|REDIS_URL|celery"
            r"|next\.js|nextjs|vercel|fly\.io)\b",
            re.IGNORECASE,
        )
        src_dir = PROJECT_ROOT / "src"
        hits: list[str] = []
        for py_file in src_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for match in phantom_pattern.finditer(content):
                rel = py_file.relative_to(PROJECT_ROOT)
                hits.append(f"{rel}: '{match.group()}'")
        assert not hits, "Phantom tech references found in source:\n" + "\n".join(hits)
