"""Initial smoke tests for Ghost AI setup and safe configuration defaults."""

from pathlib import Path

from fastapi.testclient import TestClient

from ghost_ai.agent import AgentEngine, TaskPlanner, ToolRegistry
from ghost_ai.api.app import create_app
from ghost_ai.config.logging_config import configure_logging
from ghost_ai.config.settings import Settings
from ghost_ai.memory import MemoryStore
from ghost_ai.providers.gemini_provider import GeminiProvider
from ghost_ai.providers.groq_provider import GroqProvider
from ghost_ai.providers.manager import ProviderManager
from ghost_ai.providers.ollama_provider import OllamaProvider


def test_settings_have_no_hardcoded_secrets() -> None:
    settings = Settings(_env_file=None)
    assert settings.groq_api_key is None
    assert settings.gemini_api_key is None
    assert settings.ghost_local_auth_token is None
    assert settings.ghost_host == "127.0.0.1"
    assert settings.provider_priority == ["groq", "gemini", "ollama"]


def test_provider_manager_local_only_override() -> None:
    settings = Settings(_env_file=None, ghost_local_only_mode=True)
    providers = {
        "groq": GroqProvider(settings),
        "gemini": GeminiProvider(settings),
        "ollama": OllamaProvider(settings),
    }
    manager = ProviderManager(settings, providers)
    assert manager.ordered_candidates() == ["ollama"]


def test_health_endpoint() -> None:
    app = create_app()
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    response = client.get("/health", headers={"X-Ghost-Token": app.state.auth_token})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["provider_priority"] == ["groq", "gemini", "ollama"]


def test_automation_package_exports_and_safety_defaults() -> None:
    automation_dir = Path(__file__).resolve().parents[1] / "src" / "ghost_ai" / "automation"
    files = sorted(p.name for p in automation_dir.iterdir() if p.is_file())
    assert {"__init__.py", "base.py", "browser.py", "desktop.py", "errors.py", "executor.py", "permissions.py", "tools.py"}.issubset(
        set(files)
    )
    settings = Settings(_env_file=None)
    assert settings.ghost_browser_headless is True
    assert settings.ghost_automation_enabled is True


def test_agent_and_memory_scaffolds(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    providers = {
        "groq": GroqProvider(settings),
        "gemini": GeminiProvider(settings),
        "ollama": OllamaProvider(settings),
    }
    manager = ProviderManager(settings, providers)
    registry = ToolRegistry()
    engine = AgentEngine(provider_manager=manager, tools=registry)
    planner = TaskPlanner()
    plan = planner.create_empty_plan("Check workspace status")
    memory = MemoryStore(tmp_path / "ghost_ai.db")

    assert engine is not None
    assert registry.list_names() == []
    assert plan.goal == "Check workspace status"
    assert plan.steps == []
    assert memory.db_path.name == "ghost_ai.db"


def test_logging_redacts_secrets(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="test-groq-secret-value",
        gemini_api_key="test-gemini-secret-value",
        ghost_local_auth_token="test-local-token",
        ghost_log_dir=tmp_path,
    )
    logger = configure_logging(settings)
    logger.info("Using keys %s and %s", "test-groq-secret-value", "test-gemini-secret-value")
    for handler in list(logger.handlers):
        handler.flush()
        logger.removeHandler(handler)
        handler.close()

    log_text = (tmp_path / "ghost_ai.log").read_text(encoding="utf-8")
    assert "test-groq-secret-value" not in log_text
    assert "test-gemini-secret-value" not in log_text
    assert "[REDACTED]" in log_text
