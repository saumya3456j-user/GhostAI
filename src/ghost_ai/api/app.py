"""FastAPI application factory and local-only task endpoints for Ghost AI."""

import hmac
import secrets
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ghost_ai import __version__
from ghost_ai.agent import (
    AgentEngine,
    TaskPlanner,
    ToolRegistry,
    create_default_tool_registry,
)
from ghost_ai.automation import (
    AutomationExecutor,
    create_automation_executor,
    register_automation_tools,
)
from ghost_ai.config.logging_config import configure_logging
from ghost_ai.config.settings import Settings, get_settings
from ghost_ai.memory import AuditLogEntry, MemoryStore, TaskRecord, ToolExecutionRecord
from ghost_ai.providers.manager import ProviderManager
from ghost_ai.vision import VisionSuite, create_vision_suite, register_vision_tools


class TaskSubmitRequest(BaseModel):
    """Payload to submit a natural-language task to the Ghost AI Agent Engine."""

    prompt: str = Field(min_length=1, max_length=16000)
    background: bool = True
    confirm_sensitive: bool = False


class TaskConfirmRequest(BaseModel):
    """Explicit user confirmation decision for a paused sensitive tool action."""

    approve: bool
    background: bool = False


class TaskStatusResponse(BaseModel):
    """Non-secret task status and progress snapshot."""

    task_id: str
    user_request: str
    status: str
    progress_message: str
    planned_steps: list[dict[str, Any]]
    tool_calls_count: int
    pending_confirmation: dict[str, Any] | None = None
    provider_used: str | None = None
    model_used: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None


class TaskResultResponse(BaseModel):
    """Completed (or failed/cancelled) task result and audit summary."""

    task_id: str
    user_request: str
    status: str
    final_result: str | None = None
    error_message: str | None = None
    provider_used: str | None = None
    model_used: str | None = None
    planned_steps: list[dict[str, Any]]
    tool_calls: list[ToolExecutionRecord]
    audit_logs: list[AuditLogEntry]
    created_at: str
    completed_at: str | None = None


class TaskListResponse(BaseModel):
    """Paginated list of recent tasks."""

    count: int
    tasks: list[TaskStatusResponse]


_LOCAL_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_hostname(host_header: str) -> str:
    raw = host_header.strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else ""
    return raw.split(":", 1)[0]


def _is_origin_allowed(origin: str, allowed_origins: list[str]) -> bool:
    cleaned = origin.strip().rstrip("/")
    if not cleaned or cleaned == "*" or cleaned.lower() == "null":
        return False
    parsed = urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc:
        return False
    origin_base = f"{parsed.scheme.lower()}://{parsed.hostname or ''}"
    for allowed in allowed_origins:
        allowed_parsed = urlparse(allowed)
        if not allowed_parsed.scheme:
            continue
        allowed_base = f"{allowed_parsed.scheme.lower()}://{allowed_parsed.hostname or ''}"
        if allowed_parsed.port is not None:
            if cleaned.lower() == allowed.lower():
                return True
        elif origin_base == allowed_base:
            return True
    return False


def _resolve_auth_token(settings: Settings) -> str:
    configured = settings.ghost_local_auth_token
    if configured is not None:
        token = configured.get_secret_value().strip()
        if token and token != "replace-with-a-random-local-token":
            return token
    return secrets.token_urlsafe(32)


def _to_status_response(record: TaskRecord) -> TaskStatusResponse:
    return TaskStatusResponse(
        task_id=record.task_id,
        user_request=record.user_request,
        status=record.status,
        progress_message=record.progress_message,
        planned_steps=record.planned_steps,
        tool_calls_count=len(record.tool_calls),
        pending_confirmation=record.pending_confirmation,
        provider_used=record.provider_used,
        model_used=record.model_used,
        created_at=record.created_at,
        updated_at=record.updated_at,
        completed_at=record.completed_at,
    )


def create_app(
    *,
    settings: Settings | None = None,
    provider_manager: ProviderManager | None = None,
    tools: ToolRegistry | None = None,
    memory: MemoryStore | None = None,
    planner: TaskPlanner | None = None,
    automation_executor: AutomationExecutor | None = None,
    vision_suite: VisionSuite | None = None,
) -> FastAPI:
    """Create the local-only FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    resolved_memory = memory or MemoryStore.from_settings(resolved_settings)
    resolved_automation = automation_executor or create_automation_executor(
        resolved_settings,
        memory=resolved_memory,
    )
    resolved_manager = provider_manager or ProviderManager.from_settings(resolved_settings)
    resolved_vision = vision_suite or create_vision_suite(
        resolved_settings,
        resolved_automation.permission_guard,
        memory=resolved_memory,
        browser=resolved_automation.browser,  # type: ignore[arg-type]
        desktop=resolved_automation.desktop,  # type: ignore[arg-type]
        provider_manager=resolved_manager,
    )
    if tools is not None:
        resolved_tools = tools
    else:
        resolved_tools = create_default_tool_registry(
            resolved_settings.allowed_roots,
            max_file_bytes=resolved_settings.ghost_agent_max_file_bytes,
        )
        register_automation_tools(
            resolved_tools,
            resolved_automation,
            timeout_seconds=resolved_settings.ghost_automation_timeout_seconds,
        )
        register_vision_tools(
            resolved_tools,
            permission_guard=resolved_automation.permission_guard,
            capture_service=resolved_vision.capture,
            ocr_engine=resolved_vision.ocr,
            detector=resolved_vision.detector,
            analyzer=resolved_vision.analyzer,
            memory=resolved_memory,
        )

    resolved_planner = planner or TaskPlanner()
    engine = AgentEngine(
        provider_manager=resolved_manager,
        tools=resolved_tools,
        planner=resolved_planner,
        memory=resolved_memory,
        settings=resolved_settings,
        kill_switch=resolved_automation.permission_guard.kill_switch,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await resolved_memory.initialize()
        try:
            yield
        finally:
            await engine.shutdown()
            await resolved_automation.shutdown()
            await resolved_memory.close()

    app = FastAPI(title="Ghost AI", version=__version__, lifespan=lifespan)
    auth_token = _resolve_auth_token(resolved_settings)
    allowed_origins = resolved_settings.allowed_origins
    app.state.auth_token = auth_token
    app.state.settings = resolved_settings
    app.state.memory = resolved_memory
    app.state.repositories = resolved_memory.repositories
    app.state.tools = resolved_tools
    app.state.provider_manager = resolved_manager
    app.state.automation = resolved_automation
    app.state.vision = resolved_vision
    app.state.engine = engine

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Response:
        host_header = request.headers.get("host", "")
        if _extract_hostname(host_header) not in _LOCAL_HOSTNAMES:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "Non-local Host header rejected."},
            )

        origin_header = request.headers.get("origin")
        if origin_header is not None and not _is_origin_allowed(origin_header, allowed_origins):
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"detail": "Unknown Origin rejected."},
            )

        provided_token = request.headers.get("x-ghost-token", "")
        if not provided_token or not hmac.compare_digest(provided_token, auth_token):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Missing or invalid X-Ghost-Token header."},
            )

        response = await call_next(request)
        if origin_header is not None:
            response.headers["Access-Control-Allow-Origin"] = origin_header.strip().rstrip("/")
            response.headers["Vary"] = "Origin"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST"
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Ghost-Token"
        return response

    @app.get("/health")
    async def health() -> dict[str, object]:
        db_connected = await resolved_memory.ping()
        return {
            "status": "ok",
            "version": __version__,
            "env": resolved_settings.ghost_app_env,
            "local_only_mode": resolved_settings.ghost_local_only_mode,
            "provider_priority": resolved_settings.provider_priority,
            "ollama_model": resolved_settings.ghost_ollama_model,
            "database": {
                "backend": "mongodb" if resolved_memory.uses_mongodb else "local",
                "database": resolved_settings.mongodb_database,
                "connected": db_connected,
            },
        }

    @app.get("/tools")
    async def list_tools() -> dict[str, object]:
        items = [
            {
                "name": tool.name,
                "description": tool.description,
                "requires_confirmation": tool.requires_confirmation,
            }
            for tool in resolved_tools.list_tools()
        ]
        return {"count": len(items), "tools": items}

    @app.get("/automation/status")
    async def automation_status() -> dict[str, object]:
        kill_switch = resolved_automation.permission_guard.kill_switch
        return {
            "enabled": resolved_settings.ghost_automation_enabled,
            "kill_switch_active": kill_switch.is_active,
            "kill_switch_reason": kill_switch.reason,
            "browser_headless": resolved_settings.ghost_browser_headless,
            "approved_apps": resolved_settings.approved_apps,
            "registered_tools_count": len(resolved_tools.list_names()),
        }

    @app.post("/automation/kill")
    async def activate_kill_switch(
        reason: str = Query(default="Activated via API"),
    ) -> dict[str, object]:
        resolved_automation.permission_guard.kill_switch.activate(reason)
        await engine.shutdown()
        await resolved_automation.shutdown()
        return {
            "kill_switch_active": True,
            "reason": reason,
        }

    @app.post("/automation/resume")
    async def reset_kill_switch() -> dict[str, object]:
        resolved_automation.permission_guard.kill_switch.reset()
        return {
            "kill_switch_active": False,
            "enabled": resolved_settings.ghost_automation_enabled,
        }

    @app.post("/tasks", response_model=TaskStatusResponse)
    async def submit_task(
        payload: TaskSubmitRequest,
        response: Response,
    ) -> TaskStatusResponse:
        if payload.background:
            record = await engine.submit_background_task(
                payload.prompt,
                confirm_sensitive=payload.confirm_sensitive,
            )
            response.status_code = status.HTTP_202_ACCEPTED
            return _to_status_response(record)

        record = await engine.run_task(
            payload.prompt,
            confirm_sensitive=payload.confirm_sensitive,
        )
        response.status_code = status.HTTP_200_OK
        return _to_status_response(record)

    @app.get("/tasks", response_model=TaskListResponse)
    async def list_tasks(
        limit: int = Query(default=20, ge=1, le=100),
    ) -> TaskListResponse:
        records = await engine.list_tasks(limit=limit)
        return TaskListResponse(
            count=len(records),
            tasks=[_to_status_response(record) for record in records],
        )

    @app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
    async def get_task_status(task_id: str) -> TaskStatusResponse:
        record = await engine.get_task(task_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        return _to_status_response(record)

    @app.get("/tasks/{task_id}/result", response_model=TaskResultResponse)
    async def get_task_result(task_id: str) -> TaskResultResponse:
        record = await engine.get_task(task_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        audit_logs = await engine.get_audit_logs(task_id)
        return TaskResultResponse(
            task_id=record.task_id,
            user_request=record.user_request,
            status=record.status,
            final_result=record.final_result,
            error_message=record.error_message,
            provider_used=record.provider_used,
            model_used=record.model_used,
            planned_steps=record.planned_steps,
            tool_calls=record.tool_calls,
            audit_logs=audit_logs,
            created_at=record.created_at,
            completed_at=record.completed_at,
        )

    @app.post("/tasks/{task_id}/cancel", response_model=TaskStatusResponse)
    async def cancel_task(task_id: str) -> TaskStatusResponse:
        record = await engine.cancel_task(task_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        return _to_status_response(record)

    @app.post("/tasks/{task_id}/confirm", response_model=TaskStatusResponse)
    async def confirm_task_action(
        task_id: str,
        payload: TaskConfirmRequest,
        response: Response,
    ) -> TaskStatusResponse:
        try:
            record = await engine.confirm_pending_action(
                task_id,
                approve=payload.approve,
                background=payload.background,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Task '{task_id}' not found.",
            )
        response.status_code = (
            status.HTTP_202_ACCEPTED if payload.background else status.HTTP_200_OK
        )
        return _to_status_response(record)

    return app
