"""Automated tests for AgentEngine, TaskPlanner, ToolRegistry, SQLite memory, and FastAPI endpoints."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pydantic import BaseModel

from ghost_ai.agent import (
    AgentEngine,
    RegisteredTool,
    TaskPlanner,
    create_default_tool_registry,
)
from ghost_ai.api.app import create_app
from ghost_ai.config.settings import Settings
from ghost_ai.memory import MemoryStore
from ghost_ai.providers import (
    BaseProvider,
    ChatMessage,
    ProviderManager,
    ProviderResponse,
    ProviderUnavailableError,
    StreamChunk,
    ToolCall,
)


class _ScriptedProvider(BaseProvider):
    """Deterministic mocked provider returning scripted responses or errors."""

    def __init__(
        self,
        name: str,
        script: list[ProviderResponse | Exception],
        *,
        delay_seconds: float = 0.0,
    ) -> None:
        self.name = name
        self._script = list(script)
        self._delay_seconds = delay_seconds
        self.seen_messages: list[list[ChatMessage]] = []

    async def health_check(self) -> bool:
        return True

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[Any] | None = None,
    ) -> ProviderResponse:
        self.seen_messages.append(list(messages))
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if not self._script:
            return ProviderResponse(provider=self.name, model="mock-model", content="Done.")
        nxt = self._script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def stream(
        self,
        messages: list[ChatMessage],
        tools: list[Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        resp = await self.generate(messages, tools)
        yield StreamChunk(
            provider=resp.provider,
            model=resp.model,
            delta=resp.content,
            tool_calls=resp.tool_calls,
            done=True,
            finish_reason=resp.finish_reason,
        )


def _setup_workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("Ghost AI local notes line 1\nline 2", encoding="utf-8")
    (workspace / ".env").write_text("GROQ_API_KEY=gsk_super_secret_should_never_leak", encoding="utf-8")
    (workspace / ".env.example").write_text("GROQ_API_KEY=", encoding="utf-8")
    sub = workspace / "sub"
    sub.mkdir()
    (sub / "readme.md").write_text("# Sub readme", encoding="utf-8")
    return workspace


# ---------------------------------------------------------------------------
# 1. Simple user task
# ---------------------------------------------------------------------------


async def test_agent_simple_user_task(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(_env_file=None, ghost_allowed_roots=str(workspace))
    memory = MemoryStore(tmp_path / "ghost.db")
    groq = _ScriptedProvider(
        "groq",
        [
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content='{"steps": [{"description": "Answer greeting", "tool_name": null}]}',
            ),
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="Hello! Ghost AI is ready.",
            ),
        ],
    )
    manager = ProviderManager(settings, {"groq": groq})
    engine = AgentEngine(
        manager,
        create_default_tool_registry(settings.allowed_roots),
        memory=memory,
        settings=settings,
    )

    record = await engine.run_task("Say hello")
    assert record.status == "completed"
    assert record.final_result == "Hello! Ghost AI is ready."
    assert record.provider_used == "groq"
    assert record.completed_at is not None


# ---------------------------------------------------------------------------
# 2 & 3. Multi-step task + built-in tool calling
# ---------------------------------------------------------------------------


async def test_agent_multistep_task_and_builtin_tools(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(
        _env_file=None,
        ghost_allowed_roots=str(workspace),
        ghost_allow_cloud_for_local_data=True,
    )
    memory = MemoryStore(tmp_path / "ghost.db")
    tools = create_default_tool_registry(settings.allowed_roots)

    # Directly verify all 5 built-in tools work cleanly.
    assert tools.list_names() == [
        "get_current_time",
        "get_system_information",
        "list_directory",
        "read_text_file",
        "search_files",
    ]
    time_res = await tools.execute("get_current_time", {"timezone_name": "UTC"})
    sys_res = await tools.execute("get_system_information", {})
    list_res = await tools.execute("list_directory", {"path": "."})
    search_res = await tools.execute("search_files", {"pattern": "*.md", "directory": "."})
    read_res = await tools.execute("read_text_file", {"path": "notes.txt"})
    assert time_res.ok and time_res.data["timezone"] == "UTC"
    assert sys_res.ok and "python_version" in sys_res.data
    assert list_res.ok and all(e["name"] != ".env" for e in list_res.data["entries"])
    assert search_res.ok and any("readme.md" in m for m in search_res.data["matches"])
    assert read_res.ok and "Ghost AI local notes" in read_res.data["content"]

    groq = _ScriptedProvider(
        "groq",
        [
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content=json.dumps(
                    {
                        "steps": [
                            {"description": "Find markdown files", "tool_name": "search_files"},
                            {"description": "Read notes.txt", "tool_name": "read_text_file"},
                        ]
                    }
                ),
            ),
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="search_files",
                        arguments={"pattern": "*.md", "directory": "."},
                    )
                ],
            ),
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="read_text_file",
                        arguments={"path": "notes.txt"},
                    )
                ],
            ),
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="Found readme.md and read notes.txt.",
            ),
        ],
    )
    manager = ProviderManager(settings, {"groq": groq})
    engine = AgentEngine(manager, tools, memory=memory, settings=settings)

    record = await engine.run_task("Find markdown files and read notes.txt")
    assert record.status == "completed"
    assert len(record.tool_calls) == 2
    assert [tc.tool_name for tc in record.tool_calls] == ["search_files", "read_text_file"]
    assert all(step["status"] == "completed" for step in record.planned_steps)
    assert record.final_result == "Found readme.md and read notes.txt."


# ---------------------------------------------------------------------------
# 4. Tool errors + adaptive replanning
# ---------------------------------------------------------------------------


async def test_agent_tool_error_triggers_replanning_and_recovery(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(
        _env_file=None,
        ghost_allowed_roots=str(workspace),
        ghost_allow_cloud_for_local_data=True,
    )
    memory = MemoryStore(tmp_path / "ghost.db")
    tools = create_default_tool_registry(settings.allowed_roots)

    groq = _ScriptedProvider(
        "groq",
        [
            # 1. Plan
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content='{"steps": [{"description": "Read missing.txt", "tool_name": "read_text_file"}]}',
            ),
            # 2. Tool call fails (file does not exist)
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="read_text_file", arguments={"path": "missing.txt"})
                ],
            ),
            # 3. Replan response from TaskPlanner
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content='{"steps": [{"description": "Read notes.txt instead", "tool_name": "read_text_file"}]}',
            ),
            # 4. Recovery tool call succeeds
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="",
                tool_calls=[
                    ToolCall(id="c2", name="read_text_file", arguments={"path": "notes.txt"})
                ],
            ),
            # 5. Final answer
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="missing.txt was not found, so I read notes.txt instead.",
            ),
        ],
    )
    manager = ProviderManager(settings, {"groq": groq})
    engine = AgentEngine(manager, tools, memory=memory, settings=settings)

    record = await engine.run_task("Read missing.txt")
    assert record.status == "completed"
    assert record.tool_calls[0].ok is False
    assert record.tool_calls[1].ok is True
    assert any(step["status"] == "failed" for step in record.planned_steps)
    assert any(step["status"] == "completed" for step in record.planned_steps)


# ---------------------------------------------------------------------------
# 5. Provider fallback inside AgentEngine
# ---------------------------------------------------------------------------


async def test_agent_provider_fallback_preserves_continuity(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(_env_file=None, ghost_allowed_roots=str(workspace))
    tools = create_default_tool_registry(settings.allowed_roots)

    groq = _ScriptedProvider(
        "groq",
        [
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content='{"steps": [{"description": "Get time", "tool_name": "get_current_time"}]}',
            ),
            ProviderResponse(
                provider="groq",
                model="llama-3.3-70b-versatile",
                content="",
                tool_calls=[
                    ToolCall(id="t1", name="get_current_time", arguments={"timezone_name": "UTC"})
                ],
            ),
            ProviderUnavailableError("groq", "Groq dropped mid-task"),
        ],
    )
    ollama = _ScriptedProvider(
        "ollama",
        [
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="Checked UTC time via fallback provider.",
            )
        ],
    )
    manager = ProviderManager(settings, {"groq": groq, "ollama": ollama})
    engine = AgentEngine(manager, tools, settings=settings)

    record = await engine.run_task("Tell me the UTC time")
    assert record.status == "completed"
    assert record.provider_used == "ollama"
    assert record.model_used == "qwen3.5:4b"
    assert any(m.role == "tool" and m.name == "get_current_time" for m in ollama.seen_messages[0])


# ---------------------------------------------------------------------------
# 6 & 7. Background execution + task cancellation
# ---------------------------------------------------------------------------


async def test_agent_background_execution_and_cancellation(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(_env_file=None, ghost_allowed_roots=str(workspace))
    memory = MemoryStore(tmp_path / "ghost.db")
    tools = create_default_tool_registry(settings.allowed_roots)

    slow_provider = _ScriptedProvider(
        "ollama",
        [
            ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Final answer"),
        ],
        delay_seconds=0.5,
    )
    manager = ProviderManager(settings, {"ollama": slow_provider})
    engine = AgentEngine(
        manager,
        tools,
        planner=TaskPlanner(enable_llm_planning=False),
        memory=memory,
        settings=settings,
    )

    bg_record = await engine.submit_background_task("Long running task")
    assert bg_record.status == "pending"

    await asyncio.sleep(0.05)
    cancelled = await engine.cancel_task(bg_record.task_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"

    persisted = await engine.get_task(bg_record.task_id)
    assert persisted is not None
    assert persisted.status == "cancelled"
    assert persisted.completed_at is not None


# ---------------------------------------------------------------------------
# 8. SQLite persistence across MemoryStore instances
# ---------------------------------------------------------------------------


async def test_sqlite_persistence_survives_reopen(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    db_path = tmp_path / "persistent.db"
    settings = Settings(_env_file=None, ghost_allowed_roots=str(workspace))
    memory = MemoryStore(db_path)

    provider = _ScriptedProvider(
        "ollama",
        [
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="get_current_time", arguments={"timezone_name": "UTC"})
                ],
            ),
            ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Time checked."),
        ],
    )
    manager = ProviderManager(settings, {"ollama": provider})
    engine = AgentEngine(
        manager,
        create_default_tool_registry(settings.allowed_roots),
        planner=TaskPlanner(enable_llm_planning=False),
        memory=memory,
        settings=settings,
    )

    record = await engine.run_task("Check UTC time")
    assert record.status == "completed"

    # Open a brand-new MemoryStore pointing at the same SQLite file.
    reopened = MemoryStore(db_path)
    loaded = await reopened.get_task(record.task_id)
    assert loaded is not None
    assert loaded.user_request == "Check UTC time"
    assert loaded.final_result == "Time checked."
    assert len(loaded.tool_calls) == 1
    audit_entries = await reopened.get_audit_logs(record.task_id)
    assert len(audit_entries) == 1
    assert audit_entries[0].tool_name == "get_current_time"
    assert audit_entries[0].status == "success"


# ---------------------------------------------------------------------------
# 9. Invalid tool arguments & confirmation enforcement
# ---------------------------------------------------------------------------


async def test_invalid_tool_arguments_and_confirmation_gate(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    tools = create_default_tool_registry([workspace])

    bad_extra = await tools.execute(
        "get_current_time",
        {"timezone_name": "UTC", "unexpected_param": "evil"},
    )
    assert bad_extra.ok is False
    assert "Invalid tool arguments" in (bad_extra.error or "")

    bad_tz = await tools.execute("get_current_time", {"timezone_name": "Mars/Olympus"})
    assert bad_tz.ok is False
    assert "Unknown timezone" in (bad_tz.error or "")

    unknown = await tools.execute("run_shell", {"cmd": "whoami"})
    assert unknown.ok is False
    assert "Unknown tool" in (unknown.error or "")

    class _SensitiveArgs(BaseModel):
        target: str

    tools.register(
        RegisteredTool(
            name="sensitive_noop",
            description="Requires confirmation.",
            args_model=_SensitiveArgs,
            handler=lambda args: {"target": args.target},
            requires_confirmation=True,
        )
    )
    denied = await tools.execute("sensitive_noop", {"target": "x"}, confirmed=False)
    assert denied.ok is False
    assert denied.status == "confirmation_required"
    allowed = await tools.execute("sensitive_noop", {"target": "x"}, confirmed=True)
    assert allowed.ok is True


# ---------------------------------------------------------------------------
# 10. Infinite-loop prevention
# ---------------------------------------------------------------------------


async def test_agent_prevents_infinite_tool_loops(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(
        _env_file=None,
        ghost_allowed_roots=str(workspace),
        ghost_agent_max_iterations=5,
    )
    tools = create_default_tool_registry(settings.allowed_roots)

    repeated_call = ToolCall(
        id="dup",
        name="get_current_time",
        arguments={"timezone_name": "UTC"},
    )
    looping_provider = _ScriptedProvider(
        "ollama",
        [
            ProviderResponse(provider="ollama", model="qwen3.5:4b", content="", tool_calls=[repeated_call]),
            ProviderResponse(provider="ollama", model="qwen3.5:4b", content="", tool_calls=[repeated_call]),
            ProviderResponse(provider="ollama", model="qwen3.5:4b", content="", tool_calls=[repeated_call]),
            ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Stopped repeating and finished."),
        ],
    )
    manager = ProviderManager(settings, {"ollama": looping_provider})
    engine = AgentEngine(
        manager,
        tools,
        planner=TaskPlanner(enable_llm_planning=False),
        settings=settings,
    )

    record = await engine.run_task("Check time")
    assert record.status == "completed"
    # Tool executed once despite 3 duplicate requests before tools were disabled.
    assert len(record.tool_calls) == 1
    assert record.final_result == "Stopped repeating and finished."


# ---------------------------------------------------------------------------
# 11. File-access restrictions (path traversal & .env protection)
# ---------------------------------------------------------------------------


async def test_file_tools_enforce_approved_directory_and_secret_restrictions(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("do not read", encoding="utf-8")

    tools = create_default_tool_registry([workspace])

    traversal = await tools.execute("read_text_file", {"path": "../outside_secret.txt"})
    assert traversal.ok is False
    assert traversal.status == "denied"

    absolute_outside = await tools.execute("list_directory", {"path": str(tmp_path)})
    assert absolute_outside.ok is False
    assert absolute_outside.status == "denied"

    env_read = await tools.execute("read_text_file", {"path": ".env"})
    assert env_read.ok is False
    assert env_read.status == "denied"

    env_search = await tools.execute("search_files", {"pattern": "*", "directory": "."})
    assert env_search.ok is True
    assert not any(Path(m).name == ".env" for m in env_search.data["matches"])


# ---------------------------------------------------------------------------
# 12. FastAPI endpoints (submit, status, result, list, cancel, token check)
# ---------------------------------------------------------------------------


def test_fastapi_task_endpoints_background_and_foreground(tmp_path: Path) -> None:
    workspace = _setup_workspace(tmp_path)
    settings = Settings(
        _env_file=None,
        ghost_allowed_roots=str(workspace),
        ghost_sqlite_path=tmp_path / "api.db",
        ghost_log_dir=tmp_path / "logs",
        ghost_local_auth_token="local-secret-token",
    )
    provider = _ScriptedProvider(
        "ollama",
        [
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="",
                tool_calls=[
                    ToolCall(id="t1", name="read_text_file", arguments={"path": "notes.txt"})
                ],
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="API read notes successfully.",
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="Foreground task OK.",
            ),
        ],
    )
    app = create_app(
        settings=settings,
        provider_manager=ProviderManager(settings, {"ollama": provider}),
        planner=TaskPlanner(enable_llm_planning=False),
        memory=MemoryStore(settings.ghost_sqlite_path),
    )

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        # Unauthorized without X-Ghost-Token when token is configured.
        unauth = client.post("/tasks", json={"prompt": "Read notes.txt"})
        assert unauth.status_code == 401

        headers = {"X-Ghost-Token": "local-secret-token"}

        # Background submission returns 202 immediately.
        submit_bg = client.post(
            "/tasks",
            json={"prompt": "Read notes.txt", "background": True},
            headers=headers,
        )
        assert submit_bg.status_code == 202
        bg_id = submit_bg.json()["task_id"]

        # Poll status until completed.
        final_status = None
        for _ in range(30):
            st_resp = client.get(f"/tasks/{bg_id}", headers=headers)
            assert st_resp.status_code == 200
            final_status = st_resp.json()["status"]
            if final_status in ("completed", "failed"):
                break
        assert final_status == "completed"

        result_resp = client.get(f"/tasks/{bg_id}/result", headers=headers)
        assert result_resp.status_code == 200
        result_body = result_resp.json()
        assert result_body["final_result"] == "API read notes successfully."
        assert result_body["provider_used"] == "ollama"
        assert len(result_body["audit_logs"]) == 1

        # Foreground submission returns 200 with completed status.
        submit_fg = client.post(
            "/tasks",
            json={"prompt": "Quick check", "background": False},
            headers=headers,
        )
        assert submit_fg.status_code == 200
        assert submit_fg.json()["status"] == "completed"

        list_resp = client.get("/tasks?limit=10", headers=headers)
        assert list_resp.status_code == 200
        assert list_resp.json()["count"] == 2

        tools_resp = client.get("/tools", headers=headers)
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["tools"]}
        assert {"read_text_file", "browser_open", "browser_search", "application_open"}.issubset(
            tool_names
        )


async def test_task_planner_parses_reasoning_model_output() -> None:
    planner = TaskPlanner()
    reasoning_output = (
        "<think>First check time, then list directory.</think>\n"
        "Here is your plan:\n"
        '{"steps": [{"description": "Check UTC time", "tool_name": "get_current_time"}]}'
        "\nHope that helps."
    )
    steps = planner._parse_steps_json(
        reasoning_output,
        ["get_current_time", "list_directory"],
    )
    assert len(steps) == 1
    assert steps[0].description == "Check UTC time"
    assert steps[0].tool_name == "get_current_time"
