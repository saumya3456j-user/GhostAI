"""Modular computer automation subsystem for Ghost AI (browser + Windows desktop)."""

from ghost_ai.automation.base import (
    AppProcessInfo,
    BrowserAdapter,
    BrowserPageInfo,
    BrowserSearchResult,
    BrowserTabInfo,
    DesktopAdapter,
    DownloadResult,
    ScreenshotResult,
    UIElementInfo,
    WindowInfo,
)
from ghost_ai.automation.browser import PlaywrightBrowserAdapter
from ghost_ai.automation.desktop import WindowsDesktopAdapter
from ghost_ai.automation.errors import (
    AutomationBlockedError,
    AutomationDisabledError,
    AutomationError,
    AutomationPermissionError,
    AutomationTimeoutError,
    BrowserAutomationError,
    DesktopAutomationError,
)
from ghost_ai.automation.executor import AutomationExecutor
from ghost_ai.automation.permissions import (
    ActionPermissionPolicy,
    AutomationKillSwitch,
    AutomationPermissionGuard,
    RiskLevel,
)
from ghost_ai.automation.tools import register_automation_tools
from ghost_ai.config.settings import Settings
from ghost_ai.memory.store import MemoryStore


def create_automation_executor(
    settings: Settings,
    *,
    memory: MemoryStore | None = None,
    kill_switch: AutomationKillSwitch | None = None,
) -> AutomationExecutor:
    """Construct a wired AutomationExecutor with Playwright and Windows desktop adapters."""
    guard = AutomationPermissionGuard(settings, kill_switch=kill_switch)
    browser = PlaywrightBrowserAdapter(settings, guard)
    desktop = WindowsDesktopAdapter(settings, guard)
    return AutomationExecutor(
        settings=settings,
        permission_guard=guard,
        browser=browser,
        desktop=desktop,
        memory=memory,
    )


__all__ = [
    "ActionPermissionPolicy",
    "AppProcessInfo",
    "AutomationBlockedError",
    "AutomationDisabledError",
    "AutomationError",
    "AutomationExecutor",
    "AutomationKillSwitch",
    "AutomationPermissionError",
    "AutomationPermissionGuard",
    "AutomationTimeoutError",
    "BrowserAdapter",
    "BrowserAutomationError",
    "BrowserPageInfo",
    "BrowserSearchResult",
    "BrowserTabInfo",
    "DesktopAdapter",
    "DesktopAutomationError",
    "DownloadResult",
    "PlaywrightBrowserAdapter",
    "RiskLevel",
    "ScreenshotResult",
    "UIElementInfo",
    "WindowInfo",
    "WindowsDesktopAdapter",
    "create_automation_executor",
    "register_automation_tools",
]
