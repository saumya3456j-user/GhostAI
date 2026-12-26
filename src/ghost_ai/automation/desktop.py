"""Windows desktop & UI Automation adapter using pywinauto, psutil, and mss."""

import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mss
import mss.tools
import psutil
from pywinauto import Desktop, mouse

from ghost_ai.automation.base import (
    AppProcessInfo,
    DesktopAdapter,
    ScreenshotResult,
    UIElementInfo,
    WindowInfo,
)
from ghost_ai.automation.errors import DesktopAutomationError
from ghost_ai.automation.permissions import AutomationPermissionGuard
from ghost_ai.config.settings import Settings

_WINDOWS_APP_EXECUTABLES = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "mspaint": "mspaint.exe",
    "explorer": "explorer.exe",
    "msedge": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
}


def _rect_to_dict(rect: Any) -> dict[str, int]:
    if rect is None:
        return {}
    return {
        "left": int(getattr(rect, "left", 0)),
        "top": int(getattr(rect, "top", 0)),
        "right": int(getattr(rect, "right", 0)),
        "bottom": int(getattr(rect, "bottom", 0)),
    }


class WindowsDesktopAdapter(DesktopAdapter):
    """Windows desktop adapter preferring UI Automation (UIA) over coordinate clicks.

    Note: Desktop UIA automation requires an active interactive Windows session and
    cannot invisibly control elevated, protected, or minimized-to-tray applications.
    """

    def __init__(
        self,
        settings: Settings,
        permission_guard: AutomationPermissionGuard,
        *,
        desktop_factory: Callable[[], Any] | None = None,
        process_iter_fn: Callable[..., Any] | None = None,
        mss_factory: Callable[[], Any] | None = None,
        popen_fn: Callable[..., Any] | None = None,
        mouse_click_fn: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings
        self._guard = permission_guard
        self._desktop_factory = desktop_factory or (lambda: Desktop(backend="uia"))
        self._process_iter = process_iter_fn or psutil.process_iter
        self._mss_factory = mss_factory or mss.mss
        self._popen = popen_fn or subprocess.Popen
        self._mouse_click = mouse_click_fn or mouse.click

    def list_applications(self, *, limit: int = 50) -> list[AppProcessInfo]:
        apps: list[AppProcessInfo] = []
        try:
            for proc in self._process_iter(["pid", "name", "status"]):
                info = getattr(proc, "info", proc)
                name = info.get("name") if isinstance(info, dict) else getattr(info, "name", "")
                pid = info.get("pid") if isinstance(info, dict) else getattr(info, "pid", 0)
                status = (
                    info.get("status") if isinstance(info, dict) else getattr(info, "status", None)
                )
                if name:
                    apps.append(AppProcessInfo(pid=int(pid), name=str(name), status=status))
                if len(apps) >= limit:
                    break
            return apps
        except Exception as exc:
            raise DesktopAutomationError(
                f"Failed to list running applications: {exc}",
                action="application_list",
            ) from exc

    def get_application_status(self, app_name: str) -> dict[str, Any]:
        needle = Path(app_name.strip()).stem.lower()
        if not needle:
            raise DesktopAutomationError("Application name cannot be empty.", action="application_status")

        running = [
            app
            for app in self.list_applications(limit=250)
            if Path(app.name).stem.lower() == needle or needle in app.name.lower()
        ]
        windows = self.get_window_info(title_query=needle, limit=10)
        return {
            "app_name": app_name,
            "running": bool(running),
            "process_count": len(running),
            "pids": [p.pid for p in running[:10]],
            "matching_windows": [w.model_dump() for w in windows],
        }

    def open_application(self, app_name: str) -> dict[str, Any]:
        normalized = self._guard.validate_approved_app(app_name)
        candidate = _WINDOWS_APP_EXECUTABLES.get(normalized, normalized)
        executable = candidate if Path(candidate).exists() else shutil.which(candidate)
        if not executable:
            raise DesktopAutomationError(
                f"Approved application '{app_name}' executable was not found on this system.",
                action="application_open",
            )

        try:
            proc = self._popen([executable], shell=False)
            return {
                "app_name": normalized,
                "executable": executable,
                "pid": getattr(proc, "pid", None),
                "launched": True,
            }
        except Exception as exc:
            raise DesktopAutomationError(
                f"Failed to launch '{app_name}': {exc}",
                action="application_open",
            ) from exc

    def _find_matching_windows(self, title_query: str | None) -> list[Any]:
        desktop = self._desktop_factory()
        all_windows = desktop.windows()
        if not title_query:
            return list(all_windows)
        needle = title_query.strip().lower()
        return [
            win
            for win in all_windows
            if needle in (win.window_text() or "").lower()
        ]

    def get_window_info(
        self,
        *,
        title_query: str | None = None,
        limit: int = 20,
    ) -> list[WindowInfo]:
        try:
            matched = self._find_matching_windows(title_query)[:limit]
            results: list[WindowInfo] = []
            for win in matched:
                title = win.window_text() or ""
                if not title and not title_query:
                    continue
                results.append(
                    WindowInfo(
                        title=title,
                        class_name=str(win.class_name() or ""),
                        handle=getattr(win, "handle", None),
                        is_visible=bool(win.is_visible()),
                        is_enabled=bool(win.is_enabled()),
                        rectangle=_rect_to_dict(win.rectangle()),
                    )
                )
            return results
        except Exception as exc:
            raise DesktopAutomationError(
                f"Failed to inspect desktop windows: {exc}",
                action="application_get_window_info",
            ) from exc

    def _select_window(self, window_title: str, action: str) -> Any:
        matches = self._find_matching_windows(window_title)
        if not matches:
            raise DesktopAutomationError(
                f"No visible window matched title '{window_title}'.",
                action=action,
            )
        return matches[0]

    def read_ui_elements(
        self,
        window_title: str,
        *,
        max_elements: int = 40,
    ) -> list[UIElementInfo]:
        try:
            win = self._select_window(window_title, "desktop_read_ui")
            elements: list[UIElementInfo] = []
            for ctrl in win.descendants():
                info = ctrl.element_info
                name = str(getattr(info, "name", "") or "")
                ctype = str(getattr(info, "control_type", "") or "")
                auto_id = str(getattr(info, "automation_id", "") or "")
                if not (name or auto_id):
                    continue
                elements.append(
                    UIElementInfo(
                        name=name,
                        control_type=ctype,
                        automation_id=auto_id,
                        is_enabled=bool(ctrl.is_enabled()),
                        rectangle=_rect_to_dict(ctrl.rectangle()),
                    )
                )
                if len(elements) >= max_elements:
                    break
            return elements
        except DesktopAutomationError:
            raise
        except Exception as exc:
            raise DesktopAutomationError(
                f"Failed to read UI elements in '{window_title}': {exc}",
                action="desktop_read_ui",
            ) from exc

    def _find_control(
        self,
        win: Any,
        control_title: str,
        control_type: str | None,
        action: str,
    ) -> Any:
        needle = control_title.strip().lower()
        for ctrl in win.descendants():
            info = ctrl.element_info
            name = str(getattr(info, "name", "") or "").lower()
            auto_id = str(getattr(info, "automation_id", "") or "").lower()
            ctype = str(getattr(info, "control_type", "") or "")
            if control_type and ctype.lower() != control_type.lower():
                continue
            if needle in (name, auto_id) or (needle and needle in name):
                return ctrl
        raise DesktopAutomationError(
            f"Accessible UI control '{control_title}' not found in window '{win.window_text()}'.",
            action=action,
        )

    def click_element(
        self,
        window_title: str,
        control_title: str,
        *,
        control_type: str | None = None,
    ) -> dict[str, Any]:
        try:
            win = self._select_window(window_title, "desktop_click")
            initial_handle = getattr(win, "handle", None)
            initial_title = win.window_text() or ""
            _ = self._find_control(win, control_title, control_type, "desktop_click")

            # Recheck window handle/visibility/enabled state and control state right before clicking.
            recheck_win = self._select_window(window_title, "desktop_click")
            recheck_handle = getattr(recheck_win, "handle", None)
            if initial_handle is not None and recheck_handle not in (None, initial_handle):
                raise DesktopAutomationError(
                    f"Target window '{window_title}' changed handle before clicking.",
                    action="desktop_click",
                )
            if hasattr(recheck_win, "is_visible") and not recheck_win.is_visible():
                raise DesktopAutomationError(
                    f"Target window '{window_title}' is not visible before clicking.",
                    action="desktop_click",
                )
            if hasattr(recheck_win, "is_enabled") and not recheck_win.is_enabled():
                raise DesktopAutomationError(
                    f"Target window '{window_title}' is disabled before clicking.",
                    action="desktop_click",
                )

            ctrl = self._find_control(recheck_win, control_title, control_type, "desktop_click")
            if hasattr(ctrl, "is_visible") and not ctrl.is_visible():
                raise DesktopAutomationError(
                    f"UI control '{control_title}' is not visible before clicking.",
                    action="desktop_click",
                )
            if hasattr(ctrl, "is_enabled") and not ctrl.is_enabled():
                raise DesktopAutomationError(
                    f"UI control '{control_title}' is disabled before clicking.",
                    action="desktop_click",
                )

            if hasattr(ctrl, "invoke"):
                ctrl.invoke()
            else:
                ctrl.click_input()

            # Verify post-click window state.
            post_matches = self._find_matching_windows(window_title)
            after_title = (post_matches[0].window_text() or "") if post_matches else None
            return {
                "window": initial_title,
                "after_window_title": after_title,
                "window_still_present": bool(post_matches),
                "control": control_title,
                "clicked": True,
                "target_rechecked": True,
                "verified_after": True,
                "method": "uia",
            }
        except DesktopAutomationError:
            raise
        except Exception as exc:
            raise DesktopAutomationError(
                f"Failed to click UI control '{control_title}': {exc}",
                action="desktop_click",
            ) from exc

    def type_text(
        self,
        window_title: str,
        control_title: str,
        text: str,
    ) -> dict[str, Any]:
        try:
            win = self._select_window(window_title, "desktop_type")
            ctrl = self._find_control(win, control_title, None, "desktop_type")
            if hasattr(ctrl, "set_edit_text"):
                ctrl.set_edit_text(text)
            else:
                ctrl.type_keys(text, with_spaces=True)
            return {
                "window": win.window_text(),
                "control": control_title,
                "typed_chars": len(text),
                "method": "uia",
            }
        except DesktopAutomationError:
            raise
        except Exception as exc:
            raise DesktopAutomationError(
                f"Failed to type into UI control '{control_title}': {exc}",
                action="desktop_type",
            ) from exc

    def take_screenshot(self, *, filename: str | None = None) -> ScreenshotResult:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        chosen = filename or f"desktop_{stamp}.png"
        output_path = self._guard.resolve_approved_output_path(chosen, subdir="screenshots")
        try:
            with self._mss_factory() as sct:
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                grab = sct.grab(monitor)
                mss.tools.to_png(grab.rgb, grab.size, output=str(output_path))
                return ScreenshotResult(
                    path=str(output_path),
                    width=int(grab.width),
                    height=int(grab.height),
                    source="desktop",
                )
        except Exception as exc:
            msg = str(exc)
            if "BitBlt" in msg or "graphics" in msg.lower():
                msg = (
                    f"{msg} (an active, unlocked interactive Windows desktop session "
                    "is required for desktop screenshots)"
                )
            raise DesktopAutomationError(
                f"Desktop screenshot failed: {msg}",
                action="desktop_screenshot",
            ) from exc

    def coordinate_click_fallback(
        self,
        x: int,
        y: int,
        *,
        button: Literal["left", "right"] = "left",
        expected_window_title: str | None = None,
    ) -> dict[str, Any]:
        if x < 0 or y < 0:
            raise DesktopAutomationError(
                "Screen coordinates must be non-negative.",
                action="desktop_coordinate_click",
            )
        if expected_window_title is not None:
            win = self._select_window(expected_window_title, "desktop_coordinate_click")
            if hasattr(win, "is_visible") and not win.is_visible():
                raise DesktopAutomationError(
                    f"Target window '{expected_window_title}' is not visible.",
                    action="desktop_coordinate_click",
                )
            rect = _rect_to_dict(win.rectangle()) if hasattr(win, "rectangle") else {}
            if (
                rect
                and rect.get("right", 0) > rect.get("left", 0)
                and rect.get("bottom", 0) > rect.get("top", 0)
                and not (rect["left"] <= x <= rect["right"] and rect["top"] <= y <= rect["bottom"])
            ):
                raise DesktopAutomationError(
                    f"Coordinates ({x}, {y}) fall outside expected window '{expected_window_title}' bounds {rect}.",
                    action="desktop_coordinate_click",
                )

        try:
            self._mouse_click(button=button, coords=(x, y))
            after_windows: list[str] = []
            if expected_window_title is not None:
                after_windows = [w.window_text() or "" for w in self._find_matching_windows(expected_window_title)]
            return {
                "x": x,
                "y": y,
                "button": button,
                "expected_window_title": expected_window_title,
                "after_window_titles": after_windows,
                "target_rechecked": True,
                "verified_after": True,
                "method": "coordinate_fallback",
            }
        except DesktopAutomationError:
            raise
        except Exception as exc:
            raise DesktopAutomationError(
                f"Coordinate click fallback failed: {exc}",
                action="desktop_coordinate_click",
            ) from exc
