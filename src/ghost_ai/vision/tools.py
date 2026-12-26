"""Registers read-only Visual Intelligence tools into the Ghost AI ToolRegistry."""

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ghost_ai.agent.tools import RegisteredTool, ToolRegistry
from ghost_ai.automation.permissions import AutomationPermissionGuard
from ghost_ai.memory.store import AuditLogEntry, MemoryStore
from ghost_ai.vision.analyzer import VisionAnalyzer
from ghost_ai.vision.base import ElementDetector, OCREngine, ScreenCaptureService
from ghost_ai.vision.errors import VisionCaptureError, VisionError, vision_logger


class _StrictVisionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScreenCaptureArgs(_StrictVisionArgs):
    source: Literal["desktop", "browser"] = "desktop"
    monitor_index: int = Field(default=1, ge=0)
    active_window: bool = False
    filename: str | None = None
    deduplicate: bool = True


class ScreenGetInfoArgs(_StrictVisionArgs):
    pass


class ScreenReadTextArgs(_StrictVisionArgs):
    screenshot_id: str | None = None
    source: Literal["desktop", "browser"] = "desktop"
    monitor_index: int = Field(default=1, ge=0)
    active_window: bool = False


class ScreenDetectElementsArgs(_StrictVisionArgs):
    screenshot_id: str | None = None
    source: Literal["desktop", "browser"] = "desktop"
    monitor_index: int = Field(default=1, ge=0)
    window_title: str | None = None
    include_cv_fallback: bool = True


class ScreenAnalyzeArgs(_StrictVisionArgs):
    screenshot_id: str | None = None
    source: Literal["desktop", "browser"] = "desktop"
    monitor_index: int = Field(default=1, ge=0)
    active_window: bool = False
    question: str | None = Field(default=None, max_length=500)
    use_vlm: bool = False


class ScreenshotGetArgs(_StrictVisionArgs):
    screenshot_id: str = Field(min_length=1)


def register_vision_tools(
    registry: ToolRegistry,
    *,
    permission_guard: AutomationPermissionGuard,
    capture_service: ScreenCaptureService,
    ocr_engine: OCREngine,
    detector: ElementDetector,
    analyzer: VisionAnalyzer,
    memory: MemoryStore | None = None,
    timeout_seconds: float = 25.0,
) -> ToolRegistry:
    """Register read-only Visual Intelligence tools into ToolRegistry."""

    async def _audited(
        tool_name: str,
        arguments: dict[str, Any],
        coro_fn: Any,
    ) -> Any:
        started = time.perf_counter()
        try:
            permission_guard.check_action(tool_name, risk_level="low", confirmed=True)
            result = await coro_fn()
            duration_ms = int((time.perf_counter() - started) * 1000)
            vision_logger.info("Vision audit | tool=%s status=success duration_ms=%d", tool_name, duration_ms)
            if memory is not None:
                await memory.append_audit_log(
                    AuditLogEntry(
                        task_id="vision",
                        tool_name=tool_name,
                        arguments=arguments,
                        status="success",
                        output_summary="Vision tool executed",
                        duration_ms=duration_ms,
                    )
                )
            return result.model_dump() if hasattr(result, "model_dump") else result
        except VisionError as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            if memory is not None:
                await memory.append_audit_log(
                    AuditLogEntry(
                        task_id="vision",
                        tool_name=tool_name,
                        arguments=arguments,
                        status="denied" if exc.status == "denied" else "error",
                        output_summary=exc.message,
                        error_info=exc.message,
                        duration_ms=duration_ms,
                    )
                )
            raise

    async def _screen_capture(args: ScreenCaptureArgs) -> dict[str, Any]:
        return await _audited(
            "screen_capture",
            args.model_dump(),
            lambda: capture_service.capture(
                source=args.source,
                monitor_index=args.monitor_index,
                active_window=args.active_window,
                filename=args.filename,
                deduplicate=args.deduplicate,
            ),
        )

    async def _screen_get_info(_args: ScreenGetInfoArgs) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            monitors = await capture_service.get_monitors()
            providers = analyzer._providers
            return {
                "monitors": [m.model_dump() for m in monitors],
                "ocr_engine": ocr_engine.engine_name,
                "vision_providers": (
                    providers.describe_vision_capabilities() if providers is not None else {}
                ),
            }

        return await _audited("screen_get_info", {}, _run)

    async def _screen_read_text(args: ScreenReadTextArgs) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            if args.screenshot_id:
                shot = await capture_service.get_screenshot(args.screenshot_id)
                if shot is None:
                    raise VisionCaptureError(
                        f"Screenshot '{args.screenshot_id}' not found.",
                        action="screen_read_text",
                    )
            else:
                shot = await capture_service.capture(
                    source=args.source,
                    monitor_index=args.monitor_index,
                    active_window=args.active_window,
                )
            from pathlib import Path

            ocr = await ocr_engine.extract_text(Path(shot.file_path))
            return {
                "screenshot_id": shot.screenshot_id,
                "ocr": ocr.model_dump(),
            }

        return await _audited("screen_read_text", args.model_dump(), _run)

    async def _screen_detect_elements(args: ScreenDetectElementsArgs) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            from pathlib import Path

            if args.screenshot_id:
                shot = await capture_service.get_screenshot(args.screenshot_id)
                if shot is None:
                    raise VisionCaptureError(
                        f"Screenshot '{args.screenshot_id}' not found.",
                        action="screen_detect_elements",
                    )
            else:
                shot = await capture_service.capture(
                    source=args.source,
                    monitor_index=args.monitor_index,
                )
            elements = await detector.detect(
                Path(shot.file_path),
                window_title=args.window_title or shot.window_title,
                include_cv_fallback=args.include_cv_fallback,
            )
            return {
                "screenshot_id": shot.screenshot_id,
                "count": len(elements),
                "elements": [el.model_dump() for el in elements],
            }

        return await _audited("screen_detect_elements", args.model_dump(), _run)

    async def _screen_analyze(args: ScreenAnalyzeArgs) -> dict[str, Any]:
        return await _audited(
            "screen_analyze",
            args.model_dump(),
            lambda: analyzer.analyze(
                screenshot_id=args.screenshot_id,
                source=args.source,
                monitor_index=args.monitor_index,
                active_window=args.active_window,
                question=args.question,
                use_vlm=args.use_vlm,
            ),
        )

    async def _screenshot_get(args: ScreenshotGetArgs) -> dict[str, Any]:
        async def _run() -> dict[str, Any]:
            shot = await capture_service.get_screenshot(args.screenshot_id)
            if shot is None:
                raise VisionCaptureError(
                    f"Screenshot '{args.screenshot_id}' not found.",
                    action="screenshot_get",
                )
            analysis = (
                await memory.get_vision_analysis_by_screenshot(args.screenshot_id)
                if memory is not None
                else None
            )
            return {
                "screenshot": shot.model_dump(),
                "analysis": analysis.model_dump(mode="json") if analysis is not None else None,
            }

        return await _audited("screenshot_get", args.model_dump(), _run)

    specs = (
        ("screen_capture", "Capture a read-only screenshot of a monitor, active window, or browser.", ScreenCaptureArgs, _screen_capture),
        ("screen_get_info", "Inspect available monitors, OCR engine, and authorized vision providers.", ScreenGetInfoArgs, _screen_get_info),
        ("screen_read_text", "Capture or load a screenshot and extract redacted text with bounding boxes via OCR.", ScreenReadTextArgs, _screen_read_text),
        ("screen_detect_elements", "Detect UI elements prioritizing Browser DOM and Windows UIA.", ScreenDetectElementsArgs, _screen_detect_elements),
        ("screen_analyze", "Run full read-only screen analysis (capture + OCR + DOM/UIA + optional local/authorized VLM).", ScreenAnalyzeArgs, _screen_analyze),
        ("screenshot_get", "Retrieve stored screenshot metadata and latest vision analysis by screenshot_id.", ScreenshotGetArgs, _screenshot_get),
    )
    for name, desc, model_cls, handler in specs:
        registry.register(
            RegisteredTool(
                name=name,
                description=desc,
                args_model=model_cls,
                handler=handler,
                requires_confirmation=False,
                risk_level="low",
                timeout_seconds=timeout_seconds,
            )
        )
    return registry
