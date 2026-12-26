"""Screenshot capture service reusing MSS, Playwright, and MongoDB metadata storage."""

import asyncio
import hashlib
import io
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mss
import mss.tools
import win32gui
from PIL import Image, UnidentifiedImageError

from ghost_ai.automation.browser import PlaywrightBrowserAdapter
from ghost_ai.automation.errors import AutomationError
from ghost_ai.automation.permissions import AutomationPermissionGuard
from ghost_ai.config.settings import Settings
from ghost_ai.memory.store import MemoryStore, ScreenshotMetadataEntry
from ghost_ai.vision.base import ScreenCaptureService
from ghost_ai.vision.errors import (
    VisionCaptureError,
    VisionDisabledError,
    VisionPermissionError,
)
from ghost_ai.vision.models import MonitorInfo, ScreenshotInfo


def _active_windows_foreground_rect() -> tuple[str, tuple[int, int, int, int]] | None:
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return None
    title = win32gui.GetWindowText(hwnd) or "Active Window"
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    if right <= left or bottom <= top:
        return None
    return title, (int(left), int(top), int(right - left), int(bottom - top))


class MSSScreenCaptureService(ScreenCaptureService):
    """Captures primary/selected displays, active windows, or active browser tabs safely."""

    def __init__(
        self,
        settings: Settings,
        permission_guard: AutomationPermissionGuard,
        *,
        memory: MemoryStore | None = None,
        browser: PlaywrightBrowserAdapter | None = None,
        mss_factory: Callable[[], Any] | None = None,
        foreground_window_fn: Callable[[], tuple[str, tuple[int, int, int, int]] | None]
        | None = None,
    ) -> None:
        self._settings = settings
        self._guard = permission_guard
        self._memory = memory
        self._browser = browser
        self._mss_factory = mss_factory or mss.mss
        self._foreground_window_fn = foreground_window_fn or _active_windows_foreground_rect

    def _ensure_enabled(self) -> None:
        if not self._settings.ghost_vision_enabled:
            raise VisionDisabledError(
                "Visual Intelligence is disabled via GHOST_VISION_ENABLED=false.",
                action="screen_capture",
            )
        try:
            self._guard.check_action("desktop_screenshot", risk_level="low")
        except AutomationError as exc:
            raise VisionDisabledError(exc.message, action="screen_capture") from exc

    def _resolve_screenshot_path(self, filename: str | None) -> Path:
        chosen = filename or (
            f"vision_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%f')}.png"
        )
        clean_name = Path(chosen).name
        if not clean_name or clean_name in (".", ".."):
            raise VisionPermissionError(f"Invalid screenshot filename '{chosen}'.")
        if not clean_name.lower().endswith(".png"):
            clean_name = f"{clean_name}.png"

        target_dir = self._settings.ghost_vision_screenshot_dir.expanduser().resolve()
        allowed_roots = [root.resolve() for root in self._settings.allowed_roots]
        if not any(target_dir.is_relative_to(root) for root in allowed_roots):
            raise VisionPermissionError(
                f"Screenshot directory '{target_dir}' is outside approved roots."
            )
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved = (target_dir / clean_name).resolve()
        if not resolved.is_relative_to(target_dir):
            raise VisionPermissionError(f"Path traversal blocked for '{chosen}'.")
        return resolved

    def _validate_image_bytes(self, png_bytes: bytes) -> tuple[int, int, int]:
        size_bytes = len(png_bytes)
        if size_bytes <= 0:
            raise VisionCaptureError("Captured screenshot is empty (0 bytes).")

        max_bytes = int(self._settings.ghost_vision_max_image_mb * 1024 * 1024)
        if size_bytes > max_bytes:
            raise VisionCaptureError(
                f"Screenshot size ({size_bytes} bytes) exceeds limit of {max_bytes} bytes."
            )

        try:
            with Image.open(io.BytesIO(png_bytes)) as img:
                width, height = img.size
        except (UnidentifiedImageError, OSError) as exc:
            raise VisionCaptureError(f"Captured image is invalid or corrupted: {exc}") from exc

        if width <= 0 or height <= 0:
            raise VisionCaptureError(f"Invalid screenshot dimensions: {width}x{height}.")
        return width, height, size_bytes

    async def get_monitors(self) -> list[MonitorInfo]:
        self._ensure_enabled()

        def _read_monitors() -> list[MonitorInfo]:
            try:
                with self._mss_factory() as sct:
                    monitors: list[MonitorInfo] = []
                    for idx, mon in enumerate(sct.monitors):
                        if idx == 0 and len(sct.monitors) > 1:
                            continue
                        monitors.append(
                            MonitorInfo(
                                index=idx,
                                left=int(mon["left"]),
                                top=int(mon["top"]),
                                width=int(mon["width"]),
                                height=int(mon["height"]),
                                is_primary=(idx == 1 or len(sct.monitors) == 1),
                            )
                        )
                    return monitors
            except Exception as exc:
                raise VisionCaptureError(f"Failed to enumerate monitors: {exc}") from exc

        return await asyncio.to_thread(_read_monitors)

    def _grab_desktop_png(
        self,
        *,
        monitor_index: int,
        active_window: bool,
    ) -> tuple[bytes, int | None, str | None]:
        window_title: str | None = None
        try:
            with self._mss_factory() as sct:
                monitors = sct.monitors
                if active_window:
                    fg = self._foreground_window_fn()
                    if fg is None:
                        raise VisionCaptureError(
                            "No active foreground desktop window is available to capture."
                        )
                    window_title, (w_left, w_top, w_width, w_height) = fg
                    virt = monitors[0]
                    v_left = int(virt["left"])
                    v_top = int(virt["top"])
                    v_right = v_left + int(virt["width"])
                    v_bottom = v_top + int(virt["height"])
                    c_left = max(w_left, v_left)
                    c_top = max(w_top, v_top)
                    c_right = min(w_left + w_width, v_right)
                    c_bottom = min(w_top + w_height, v_bottom)
                    if c_right <= c_left or c_bottom <= c_top:
                        raise VisionCaptureError(
                            f"Active window '{window_title}' is outside visible display bounds."
                        )
                    region = {
                        "left": c_left,
                        "top": c_top,
                        "width": c_right - c_left,
                        "height": c_bottom - c_top,
                    }
                    selected_monitor: int | None = None
                else:
                    if monitor_index < 0 or monitor_index >= len(monitors):
                        raise VisionCaptureError(
                            f"Monitor index {monitor_index} out of range (available: 0..{len(monitors) - 1})."
                        )
                    region = monitors[monitor_index]
                    selected_monitor = monitor_index

                grab = sct.grab(region)
                png_bytes = mss.tools.to_png(grab.rgb, grab.size)
                return bytes(png_bytes), selected_monitor, window_title
        except VisionCaptureError:
            raise
        except Exception as exc:
            msg = str(exc)
            if "BitBlt" in msg or "graphics" in msg.lower():
                msg = (
                    f"{msg} (an active, unlocked interactive Windows desktop session "
                    "is required for screen capture)"
                )
            raise VisionCaptureError(f"Desktop capture failed: {msg}") from exc

    async def capture(
        self,
        *,
        source: Literal["desktop", "browser"] = "desktop",
        monitor_index: int = 1,
        active_window: bool = False,
        filename: str | None = None,
        deduplicate: bool = True,
    ) -> ScreenshotInfo:
        self._ensure_enabled()
        selected_monitor: int | None = None
        window_title: str | None = None

        if source == "browser":
            if self._browser is None:
                raise VisionCaptureError("Browser adapter is not configured for browser capture.")
            shot = await self._browser.screenshot(filename=filename)
            saved_path = Path(shot.path)
            png_bytes = await asyncio.to_thread(saved_path.read_bytes)
            width, height, size_bytes = self._validate_image_bytes(png_bytes)
            sha256 = hashlib.sha256(png_bytes).hexdigest()
            screenshot_id = uuid.uuid4().hex[:16]
            info = ScreenshotInfo(
                screenshot_id=screenshot_id,
                file_path=str(saved_path),
                capture_source="browser",
                width=width,
                height=height,
                size_bytes=size_bytes,
                sha256=sha256,
                deduplicated=False,
            )
            if self._memory is not None:
                await self._memory.record_screenshot(
                    ScreenshotMetadataEntry(
                        screenshot_id=info.screenshot_id,
                        file_path=info.file_path,
                        capture_source="browser",
                        metadata={
                            "width": info.width,
                            "height": info.height,
                            "size_bytes": info.size_bytes,
                            "sha256": info.sha256,
                        },
                        timestamp=info.timestamp,
                    )
                )
            return info

        png_bytes, selected_monitor, window_title = await asyncio.to_thread(
            self._grab_desktop_png,
            monitor_index=monitor_index,
            active_window=active_window,
        )
        width, height, size_bytes = self._validate_image_bytes(png_bytes)
        sha256 = hashlib.sha256(png_bytes).hexdigest()

        if deduplicate and self._memory is not None:
            existing = await self._memory.find_screenshot_by_sha256(sha256)
            if existing is not None and Path(existing.file_path).exists():
                meta = existing.metadata
                return ScreenshotInfo(
                    screenshot_id=existing.screenshot_id,
                    file_path=existing.file_path,
                    capture_source=existing.capture_source,
                    monitor_index=meta.get("monitor_index"),
                    window_title=meta.get("window_title"),
                    width=int(meta.get("width", width)),
                    height=int(meta.get("height", height)),
                    size_bytes=int(meta.get("size_bytes", size_bytes)),
                    sha256=sha256,
                    deduplicated=True,
                    timestamp=existing.timestamp,
                )

        output_path = self._resolve_screenshot_path(filename)
        await asyncio.to_thread(output_path.write_bytes, png_bytes)

        info = ScreenshotInfo(
            file_path=str(output_path),
            capture_source="desktop",
            monitor_index=selected_monitor,
            window_title=window_title,
            width=width,
            height=height,
            size_bytes=size_bytes,
            sha256=sha256,
            deduplicated=False,
        )
        if self._memory is not None:
            await self._memory.record_screenshot(
                ScreenshotMetadataEntry(
                    screenshot_id=info.screenshot_id,
                    file_path=info.file_path,
                    capture_source="desktop",
                    metadata={
                        "monitor_index": info.monitor_index,
                        "window_title": info.window_title,
                        "width": info.width,
                        "height": info.height,
                        "size_bytes": info.size_bytes,
                        "sha256": info.sha256,
                    },
                    timestamp=info.timestamp,
                )
            )
        return info

    async def get_screenshot(self, screenshot_id: str) -> ScreenshotInfo | None:
        if self._memory is None:
            return None
        entry = await self._memory.get_screenshot(screenshot_id)
        if entry is None:
            return None
        meta = entry.metadata
        return ScreenshotInfo(
            screenshot_id=entry.screenshot_id,
            file_path=entry.file_path,
            capture_source=entry.capture_source,
            monitor_index=meta.get("monitor_index"),
            window_title=meta.get("window_title"),
            width=int(meta.get("width", 1)),
            height=int(meta.get("height", 1)),
            size_bytes=int(meta.get("size_bytes", 1)),
            sha256=str(meta.get("sha256", "")),
            deduplicated=False,
            timestamp=entry.timestamp,
        )
