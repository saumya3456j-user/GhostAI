"""Standardized exceptions and logging channel for Ghost AI automation."""

import logging

automation_logger = logging.getLogger("ghost_ai.automation")


class AutomationError(Exception):
    """Base exception raised by browser or desktop automation subsystems."""

    def __init__(
        self,
        message: str,
        *,
        action: str = "automation",
        status: str = "error",
    ) -> None:
        self.action = action
        self.message = message
        self.status = status
        super().__init__(f"[{action}] {message}")


class AutomationDisabledError(AutomationError):
    """Raised when automation is disabled or the global kill switch is active."""

    def __init__(self, message: str = "Automation is disabled by the kill switch.", *, action: str = "kill_switch") -> None:
        super().__init__(message, action=action, status="denied")


class AutomationPermissionError(AutomationError):
    """Raised when an operation is unauthorized or lacks required confirmation."""

    def __init__(
        self,
        message: str,
        *,
        action: str = "permission",
        status: str = "denied",
    ) -> None:
        super().__init__(message, action=action, status=status)


class AutomationTimeoutError(AutomationError):
    """Raised when a browser or desktop automation step exceeds its timeout."""

    def __init__(self, message: str, *, action: str = "timeout") -> None:
        super().__init__(message, action=action, status="timeout")


class AutomationBlockedError(AutomationError):
    """Raised when a target website presents a CAPTCHA, auth wall, or anti-bot gate."""

    def __init__(self, message: str, *, action: str = "browser") -> None:
        super().__init__(message, action=action, status="denied")


class BrowserAutomationError(AutomationError):
    """Raised on Playwright browser failures."""


class DesktopAutomationError(AutomationError):
    """Raised on Windows desktop/UI automation failures."""
