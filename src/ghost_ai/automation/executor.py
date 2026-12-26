"""Unified AutomationExecutor enforcing permissions, kill switch, timeouts, and audits."""

import asyncio
import inspect
import json
import time
from collections.abc import Callable
from typing import Any

from ghost_ai.automation.base import BrowserAdapter, DesktopAdapter, ScreenshotResult
from ghost_ai.automation.errors import (
    AutomationError,
    AutomationTimeoutError,
    automation_logger,
)
from ghost_ai.automation.permissions import AutomationPermissionGuard, RiskLevel
from ghost_ai.config.settings import Settings
from ghost_ai.memory.store import (
    AuditLogEntry,
    AutomationLogEntry,
    MemoryStore,
    ScreenshotMetadataEntry,
)


class AutomationExecutor:
    """Executes browser and desktop automation actions under centralized guardrails."""

    def __init__(
        self,
        settings: Settings,
        permission_guard: AutomationPermissionGuard,
        browser: BrowserAdapter,
        desktop: DesktopAdapter,
        *,
        memory: MemoryStore | None = None,
    ) -> None:
        self._settings = settings
        self._guard = permission_guard
        self._browser = browser
        self._desktop = desktop
        self._memory = memory

    @property
    def permission_guard(self) -> AutomationPermissionGuard:
        return self._guard

    @property
    def browser(self) -> BrowserAdapter:
        return self._browser

    @property
    def desktop(self) -> DesktopAdapter:
        return self._desktop

    async def shutdown(self) -> None:
        """Close underlying automation resources cleanly."""
        await self._browser.close()

    async def run_action(
        self,
        action: str,
        fn: Callable[[], Any],
        *,
        risk_level: RiskLevel | None = None,
        confirmed: bool = False,
        arguments: dict[str, Any] | None = None,
        task_id: str = "automation",
        timeout_seconds: float | None = None,
    ) -> Any:
        """Validate permissions, enforce timeout, execute action, and write audit log."""
        started = time.perf_counter()
        timeout = timeout_seconds or self._settings.ghost_automation_timeout_seconds
        safe_args = arguments or {}

        try:
            policy = self._guard.check_action(
                action,
                risk_level=risk_level,
                confirmed=confirmed,
            )
            if inspect.iscoroutinefunction(fn):
                result = await asyncio.wait_for(fn(), timeout=timeout)
            else:
                raw = await asyncio.wait_for(asyncio.to_thread(fn), timeout=timeout)
                result = (
                    await asyncio.wait_for(raw, timeout=timeout)
                    if inspect.isawaitable(raw)
                    else raw
                )
            duration_ms = int((time.perf_counter() - started) * 1000)
            await self._record_screenshot_if_any(result, task_id=task_id, action=action)
            await self._audit(
                task_id=task_id,
                action=action,
                risk_level=policy.risk_level,
                arguments=safe_args,
                status="success",
                summary=self._summarize_output(result),
                duration_ms=duration_ms,
            )
            return result
        except TimeoutError as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            err = AutomationTimeoutError(
                f"Automation action '{action}' timed out after {timeout}s.",
                action=action,
            )
            await self._audit(
                task_id=task_id,
                action=action,
                risk_level=risk_level or "medium",
                arguments=safe_args,
                status="timeout",
                summary=err.message,
                duration_ms=duration_ms,
            )
            raise err from exc
        except AutomationError as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            audit_status = (
                exc.status
                if exc.status in ("denied", "timeout", "confirmation_required")
                else "error"
            )
            await self._audit(
                task_id=task_id,
                action=action,
                risk_level=risk_level or "medium",
                arguments=safe_args,
                status=audit_status,  # type: ignore[arg-type]
                summary=exc.message,
                duration_ms=duration_ms,
            )
            raise

    def _summarize_output(self, result: Any) -> str:
        if hasattr(result, "model_dump"):
            payload = result.model_dump()
        else:
            payload = result
        return json.dumps(payload, default=str)[:800]

    async def _record_screenshot_if_any(
        self,
        result: Any,
        *,
        task_id: str,
        action: str,
    ) -> None:
        if self._memory is None:
            return
        if isinstance(result, ScreenshotResult):
            await self._memory.record_screenshot(
                ScreenshotMetadataEntry(
                    file_path=result.path,
                    capture_source=result.source,
                    metadata={
                        "task_id": task_id,
                        "action": action,
                        "width": result.width,
                        "height": result.height,
                    },
                )
            )

    async def _audit(
        self,
        *,
        task_id: str,
        action: str,
        risk_level: str,
        arguments: dict[str, Any],
        status: str,
        summary: str,
        duration_ms: int,
    ) -> None:
        automation_logger.info(
            "Automation audit | action=%s risk=%s status=%s duration_ms=%d",
            action,
            risk_level,
            status,
            duration_ms,
        )
        if self._memory is not None:
            error_info = summary if status != "success" else None
            await self._memory.append_automation_log(
                AutomationLogEntry(
                    task_id=task_id,
                    tool_name=action,
                    action_details={"arguments": arguments, "summary": summary[:400]},
                    permission_level=risk_level,  # type: ignore[arg-type]
                    execution_status=status,  # type: ignore[arg-type]
                    error_info=error_info,
                    duration_ms=duration_ms,
                )
            )
            await self._memory.append_audit_log(
                AuditLogEntry(
                    task_id=task_id,
                    tool_name=action,
                    arguments=arguments,
                    status=status,  # type: ignore[arg-type]
                    output_summary=summary,
                    error_info=error_info,
                    duration_ms=duration_ms,
                )
            )
