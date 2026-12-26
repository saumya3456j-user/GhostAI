"""Security hardening and attack tests for Ghost AI."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ghost_ai.api.app import create_app
from ghost_ai.config.settings import Settings
from ghost_ai.memory import MemoryStore
from ghost_ai.providers import BaseProvider, ChatMessage, ProviderManager, ProviderResponse


class _SafeDummyProvider(BaseProvider):
    name = "ollama"
    is_cloud = False

    async def health_check(self) -> bool:
        return True

    async def generate(self, messages: list[ChatMessage], tools: Any = None) -> ProviderResponse:
        return ProviderResponse(provider="ollama", model="qwen3.5:4b", content="OK")

    async def stream(self, messages: list[ChatMessage], tools: Any = None):
        raise NotImplementedError


def test_api_requires_random_token_and_rejects_bad_host_and_origin(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        ghost_allowed_roots=str(tmp_path),
        ghost_sqlite_path=tmp_path / "sec.json",
        ghost_log_dir=tmp_path / "logs",
        ghost_allowed_origins="http://127.0.0.1,http://localhost,*",
    )
    assert "*" not in settings.allowed_origins

    app = create_app(
        settings=settings,
        provider_manager=ProviderManager(settings, {"ollama": _SafeDummyProvider()}),
        memory=MemoryStore(settings.ghost_sqlite_path),
    )
    assert len(app.state.auth_token) >= 32

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        # 1. Every endpoint rejects missing or invalid token
        for method, path in (
            ("GET", "/health"),
            ("GET", "/tools"),
            ("GET", "/automation/status"),
            ("GET", "/tasks"),
        ):
            r_missing = client.request(method, path)
            assert r_missing.status_code == 401, f"{path} allowed missing token!"
            r_bad = client.request(method, path, headers={"X-Ghost-Token": "wrong-token"})
            assert r_bad.status_code == 401, f"{path} allowed wrong token!"

        valid_headers = {"X-Ghost-Token": app.state.auth_token}

        # 2. DNS rebinding / non-local Host rejected
        for evil_host in ("evil.attacker.com:8765", "192.168.1.50:8765", "testserver"):
            r_host = client.get(
                "/health",
                headers={**valid_headers, "Host": evil_host},
            )
            assert r_host.status_code == 403

        # 3. Unknown / null / wildcard Origins rejected (CSRF defense)
        for evil_origin in ("https://evil.com", "http://192.168.1.2:3000", "null", "*"):
            r_origin = client.get(
                "/health",
                headers={**valid_headers, "Origin": evil_origin},
            )
            assert r_origin.status_code == 403

        # 4. Allowed local Origin receives exact origin header, never '*'
        r_ok = client.get(
            "/health",
            headers={**valid_headers, "Origin": "http://localhost:3000"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["access-control-allow-origin"] == "http://localhost:3000"
        assert r_ok.headers["access-control-allow-origin"] != "*"
