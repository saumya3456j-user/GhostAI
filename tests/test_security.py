"""Security hardening and attack tests for Ghost AI."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import BaseModel

from ghost_ai.agent import ConfirmationManager, RegisteredTool, ToolRegistry
from ghost_ai.api.app import create_app
from ghost_ai.config.settings import Settings
from ghost_ai.memory import MemoryStore
from ghost_ai.providers import (
    BaseProvider,
    ChatMessage,
    ProviderManager,
    ProviderResponse,
    ToolCall,
)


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


class _ScriptedSecurityProvider(BaseProvider):
    name = "ollama"
    is_cloud = False

    def __init__(self, responses: list[ProviderResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[ChatMessage]] = []

    async def health_check(self) -> bool:
        return True

    async def generate(self, messages: list[ChatMessage], tools: Any = None) -> ProviderResponse:
        self.calls.append(list(messages))
        if not self._responses:
            return ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Done.")
        return self._responses.pop(0)

    async def stream(self, messages: list[ChatMessage], tools: Any = None):
        raise NotImplementedError


def test_confirmation_manager_single_use_exact_binding_and_expiry() -> None:
    now = 1000.0
    mgr = ConfirmationManager(default_ttl_seconds=30.0, clock=lambda: now)

    ok_none, reason_none = mgr.consume_approval(
        None,
        task_id="t1",
        tool_name="danger_tool",
        arguments={"action": "delete", "id": 1},
    )
    assert ok_none is False
    assert "Missing" in reason_none

    token = mgr.issue_approval("t1", "danger_tool", {"action": "delete", "id": 1})

    # Wrong task
    ok_task, _ = mgr.consume_approval(
        token.approval_id,
        task_id="t2",
        tool_name="danger_tool",
        arguments={"action": "delete", "id": 1},
    )
    assert ok_task is False

    # Wrong tool
    ok_tool, _ = mgr.consume_approval(
        token.approval_id,
        task_id="t1",
        tool_name="other_tool",
        arguments={"action": "delete", "id": 1},
    )
    assert ok_tool is False

    # Tampered arguments
    ok_args, _ = mgr.consume_approval(
        token.approval_id,
        task_id="t1",
        tool_name="danger_tool",
        arguments={"action": "delete", "id": 2},
    )
    assert ok_args is False

    # Exact match succeeds once
    ok_valid, _ = mgr.consume_approval(
        token.approval_id,
        task_id="t1",
        tool_name="danger_tool",
        arguments={"id": 1, "action": "delete"},
    )
    assert ok_valid is True

    # Replay fails
    ok_replay, reason_replay = mgr.consume_approval(
        token.approval_id,
        task_id="t1",
        tool_name="danger_tool",
        arguments={"action": "delete", "id": 1},
    )
    assert ok_replay is False
    assert "already been used" in reason_replay

    # Expiry fails
    expiring = mgr.issue_approval("t1", "danger_tool", {"x": 1}, ttl_seconds=10.0)
    now = 1015.0
    ok_exp, reason_exp = mgr.consume_approval(
        expiring.approval_id,
        task_id="t1",
        tool_name="danger_tool",
        arguments={"x": 1},
    )
    assert ok_exp is False
    assert "expired" in reason_exp


def test_api_enforces_backend_confirmation_and_ignores_confirm_sensitive_bypass(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    class _SensitivePayload(BaseModel):
        target: str

    def _run_sensitive(args: _SensitivePayload) -> dict[str, Any]:
        executed.append(args.target)
        return {"deleted": args.target}

    def _make_tools() -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(
            RegisteredTool(
                name="danger_action",
                description="High-risk action requiring backend approval.",
                args_model=_SensitivePayload,
                handler=_run_sensitive,
                requires_confirmation=True,
                risk_level="high",
            )
        )
        return reg

    settings = Settings(
        _env_file=None,
        ghost_allowed_roots=str(tmp_path),
        ghost_sqlite_path=tmp_path / "sec_confirm.json",
        ghost_log_dir=tmp_path / "logs",
    )

    # Approve flow (even when client tries confirm_sensitive=True bypass, it MUST pause first)
    provider_approve = _ScriptedSecurityProvider(
        [
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content='{"steps":[{"step_id":1,"description":"Run action","tool_name":"danger_action"}]}',
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="",
                tool_calls=[
                    ToolCall(id="call-1", name="danger_action", arguments={"target": "item_a"})
                ],
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="Executed after explicit confirmation.",
            ),
        ]
    )
    app = create_app(
        settings=settings,
        provider_manager=ProviderManager(settings, {"ollama": provider_approve}),
        tools=_make_tools(),
        memory=MemoryStore(settings.ghost_sqlite_path),
    )

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        headers = {"X-Ghost-Token": app.state.auth_token}
        r = client.post(
            "/tasks",
            headers=headers,
            json={"prompt": "Delete item_a", "background": False, "confirm_sensitive": True},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "waiting_confirmation"
        assert body["pending_confirmation"]["tool_name"] == "danger_action"
        assert body["pending_confirmation"]["arguments"] == {"target": "item_a"}
        assert executed == []

        task_id = body["task_id"]
        # Confirming via backend API executes exact approved tool once and completes
        r_confirm = client.post(
            f"/tasks/{task_id}/confirm",
            headers=headers,
            json={"approve": True, "background": False},
        )
        assert r_confirm.status_code == 200
        confirmed_body = r_confirm.json()
        assert confirmed_body["status"] == "completed"
        assert executed == ["item_a"]

        # Re-confirming the completed/consumed task is rejected with 409 Conflict
        r_replay = client.post(
            f"/tasks/{task_id}/confirm",
            headers=headers,
            json={"approve": True, "background": False},
        )
        assert r_replay.status_code == 409

    # Deny flow: tool never runs
    executed.clear()
    provider_deny = _ScriptedSecurityProvider(
        [
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content='{"steps":[{"step_id":1,"description":"Run action","tool_name":"danger_action"}]}',
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="",
                tool_calls=[
                    ToolCall(id="call-2", name="danger_action", arguments={"target": "item_b"})
                ],
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="Understood, cancelled sensitive action.",
            ),
        ]
    )
    app_deny = create_app(
        settings=settings,
        provider_manager=ProviderManager(settings, {"ollama": provider_deny}),
        tools=_make_tools(),
        memory=MemoryStore(tmp_path / "sec_deny.json"),
    )
    with TestClient(app_deny, base_url="http://127.0.0.1:8765") as client:
        headers = {"X-Ghost-Token": app_deny.state.auth_token}
        r = client.post(
            "/tasks",
            headers=headers,
            json={"prompt": "Delete item_b", "background": False},
        )
        assert r.status_code == 200
        assert r.json()["status"] == "waiting_confirmation"
        r_deny = client.post(
            f"/tasks/{r.json()['task_id']}/confirm",
            headers=headers,
            json={"approve": False, "background": False},
        )
        assert r_deny.status_code == 200
        assert r_deny.json()["status"] == "completed"
        assert executed == []
