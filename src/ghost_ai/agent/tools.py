"""Modular Tool Registry with input validation, timeouts, and confirmation checks."""

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from ghost_ai.agent.confirmation import ConfirmationManager
from ghost_ai.providers.base import ToolDefinition


class ToolResult(BaseModel):
    """Standardized output returned by every tool execution."""

    tool_name: str
    ok: bool
    data: Any = None
    error: str | None = None
    status: str = "success"
    duration_ms: int = 0


@dataclass(frozen=True)
class RegisteredTool:
    """Describes a callable tool exposed to the Agent Engine."""

    name: str
    description: str
    handler: Callable[..., Any]
    args_model: type[BaseModel] | None = None
    parameters_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    requires_confirmation: bool = True
    risk_level: Literal["low", "medium", "high"] = "high"
    timeout_seconds: float | None = None

    def resolved_schema(self) -> dict[str, Any]:
        """Return JSON schema derived from args_model or explicit parameters_schema."""
        if self.args_model is not None:
            return self.args_model.model_json_schema()
        return self.parameters_schema


class ToolRegistry:
    """Stores approved tools, validates inputs, and executes them safely."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        """Register a tool with a unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> RegisteredTool | None:
        """Look up a registered tool by name."""
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        """Return sorted names of all registered tools."""
        return sorted(self._tools)

    def list_tools(self) -> list[RegisteredTool]:
        """Return registered tools sorted by name."""
        return [self._tools[name] for name in self.list_names()]

    def to_provider_tools(self) -> list[ToolDefinition]:
        """Convert registered tools to provider-agnostic ToolDefinition schemas."""
        return [
            ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters=tool.resolved_schema(),
            )
            for tool in self.list_tools()
        ]

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 10.0,
        confirmed: bool = False,
        approval_id: str | None = None,
        task_id: str = "direct",
        confirmation_manager: ConfirmationManager | None = None,
        require_confirmation_override: bool = False,
    ) -> ToolResult:
        """Validate inputs, enforce backend confirmation & timeout, and execute a tool."""
        started = time.perf_counter()
        raw_args = arguments or {}
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Unknown tool '{name}'.",
                status="error",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        if not isinstance(raw_args, dict):
            return ToolResult(
                tool_name=name,
                ok=False,
                error="Tool arguments must be a JSON object.",
                status="error",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        try:
            validated: Any = (
                tool.args_model.model_validate(raw_args)
                if tool.args_model is not None
                else raw_args
            )
        except ValidationError as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Invalid tool arguments: {exc.errors()}",
                status="error",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        needs_confirmation = tool.requires_confirmation or require_confirmation_override
        if needs_confirmation:
            if confirmation_manager is not None:
                approved, reason = confirmation_manager.consume_approval(
                    approval_id,
                    task_id=task_id,
                    tool_name=name,
                    arguments=raw_args,
                )
                if not approved:
                    return ToolResult(
                        tool_name=name,
                        ok=False,
                        error=f"Confirmation required before executing '{name}': {reason}",
                        status="confirmation_required",
                        duration_ms=int((time.perf_counter() - started) * 1000),
                    )
            elif not confirmed:
                return ToolResult(
                    tool_name=name,
                    ok=False,
                    error=f"Confirmation required before executing sensitive tool '{name}'.",
                    status="confirmation_required",
                    duration_ms=int((time.perf_counter() - started) * 1000),
                )

        from ghost_ai.automation.errors import AutomationError

        try:
            if inspect.iscoroutinefunction(tool.handler):
                coro = (
                    tool.handler(validated)
                    if tool.args_model is not None
                    else tool.handler(**validated)
                )
            else:
                coro = asyncio.to_thread(
                    tool.handler, validated
                ) if tool.args_model is not None else asyncio.to_thread(
                    tool.handler, **validated
                )

            effective_timeout = tool.timeout_seconds or timeout_seconds
            output = await asyncio.wait_for(coro, timeout=effective_timeout)
            return ToolResult(
                tool_name=name,
                ok=True,
                data=output,
                status="success",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except TimeoutError:
            effective_timeout = tool.timeout_seconds or timeout_seconds
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Tool '{name}' timed out after {effective_timeout}s.",
                status="timeout",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except AutomationError as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=exc.message,
                status=exc.status,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except PermissionError as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=str(exc),
                status="denied",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except (ValueError, FileNotFoundError, IsADirectoryError, NotADirectoryError, OSError) as exc:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=str(exc),
                status="error",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
