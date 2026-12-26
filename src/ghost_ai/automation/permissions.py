"""Risk classification, permission guardrails, and global kill switch for automation."""

import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ghost_ai.automation.errors import (
    AutomationDisabledError,
    AutomationPermissionError,
    automation_logger,
)
from ghost_ai.config.settings import Settings

RiskLevel = Literal["low", "medium", "high"]

_BLOCKED_EXECUTABLES = frozenset(
    {
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "wt",
        "wt.exe",
        "bash",
        "bash.exe",
        "sh",
        "python",
        "python.exe",
        "regedit",
        "regedit.exe",
        "reg",
        "reg.exe",
        "taskkill",
        "taskkill.exe",
        "format",
    }
)


class ActionPermissionPolicy(BaseModel):
    """Declares risk level and confirmation policy for a single automation action."""

    action: str
    risk_level: RiskLevel
    description: str
    always_require_confirmation: bool = False


DEFAULT_ACTION_POLICIES: dict[str, ActionPermissionPolicy] = {
    # Low-risk
    "browser_read_page": ActionPermissionPolicy(
        action="browser_read_page",
        risk_level="low",
        description="Read text and links from the active webpage.",
    ),
    "browser_search": ActionPermissionPolicy(
        action="browser_search",
        risk_level="low",
        description="Search public web search engines and extract result summaries.",
    ),
    "browser_scroll": ActionPermissionPolicy(
        action="browser_scroll",
        risk_level="low",
        description="Scroll the current webpage.",
    ),
    "browser_screenshot": ActionPermissionPolicy(
        action="browser_screenshot",
        risk_level="low",
        description="Capture a browser screenshot to an approved directory.",
    ),
    "browser_manage_tabs": ActionPermissionPolicy(
        action="browser_manage_tabs",
        risk_level="low",
        description="List, open, switch, or close browser tabs.",
    ),
    "application_list": ActionPermissionPolicy(
        action="application_list",
        risk_level="low",
        description="List running local applications.",
    ),
    "application_status": ActionPermissionPolicy(
        action="application_status",
        risk_level="low",
        description="Check whether an application is running.",
    ),
    "application_get_window_info": ActionPermissionPolicy(
        action="application_get_window_info",
        risk_level="low",
        description="Read accessible metadata about open windows.",
    ),
    "desktop_read_ui": ActionPermissionPolicy(
        action="desktop_read_ui",
        risk_level="low",
        description="Inspect accessible UI elements in a window.",
    ),
    "desktop_screenshot": ActionPermissionPolicy(
        action="desktop_screenshot",
        risk_level="low",
        description="Take a desktop screenshot to an approved directory.",
    ),
    "screen_capture": ActionPermissionPolicy(
        action="screen_capture",
        risk_level="low",
        description="Capture a read-only screenshot of a display, active window, or browser.",
    ),
    "screen_get_info": ActionPermissionPolicy(
        action="screen_get_info",
        risk_level="low",
        description="Inspect available monitors, OCR engine, and vision capabilities.",
    ),
    "screen_read_text": ActionPermissionPolicy(
        action="screen_read_text",
        risk_level="low",
        description="Extract redacted text and bounding boxes from a screenshot via OCR.",
    ),
    "screen_detect_elements": ActionPermissionPolicy(
        action="screen_detect_elements",
        risk_level="low",
        description="Detect UI elements via DOM, Windows UIA, OCR, or CV fallback.",
    ),
    "screen_analyze": ActionPermissionPolicy(
        action="screen_analyze",
        risk_level="low",
        description="Run read-only multi-signal screen analysis.",
    ),
    "screenshot_get": ActionPermissionPolicy(
        action="screenshot_get",
        risk_level="low",
        description="Retrieve stored screenshot metadata and vision analysis.",
    ),
    # Medium-risk
    "browser_open": ActionPermissionPolicy(
        action="browser_open",
        risk_level="medium",
        description="Open an HTTP/HTTPS URL in the browser.",
    ),
    "browser_click": ActionPermissionPolicy(
        action="browser_click",
        risk_level="medium",
        description="Click a navigation button or link on the webpage.",
    ),
    "browser_type": ActionPermissionPolicy(
        action="browser_type",
        risk_level="medium",
        description="Fill a form input field without submitting.",
    ),
    "browser_download": ActionPermissionPolicy(
        action="browser_download",
        risk_level="medium",
        description="Download a file into an approved directory.",
    ),
    "application_open": ActionPermissionPolicy(
        action="application_open",
        risk_level="medium",
        description="Launch an explicitly approved local application.",
    ),
    "desktop_click": ActionPermissionPolicy(
        action="desktop_click",
        risk_level="medium",
        description="Click an accessible UI element in an approved window.",
    ),
    "desktop_type": ActionPermissionPolicy(
        action="desktop_type",
        risk_level="medium",
        description="Type text into a selected accessible UI input field.",
    ),
    # High-risk (explicit confirmation required)
    "browser_submit_form": ActionPermissionPolicy(
        action="browser_submit_form",
        risk_level="high",
        description="Submit a web form or trigger a state-changing web submission.",
        always_require_confirmation=True,
    ),
    "desktop_coordinate_click": ActionPermissionPolicy(
        action="desktop_coordinate_click",
        risk_level="high",
        description="Controlled coordinate-based mouse click fallback.",
        always_require_confirmation=True,
    ),
}


class AutomationKillSwitch:
    """Thread-safe global kill switch that halts all computer automation immediately."""

    def __init__(self, *, active: bool = False, reason: str | None = None) -> None:
        self._lock = threading.Lock()
        self._active = active
        self._reason = reason

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def activate(self, reason: str = "Activated by user") -> None:
        with self._lock:
            self._active = True
            self._reason = reason
        automation_logger.warning("Automation kill switch ACTIVATED: %s", reason)

    def reset(self) -> None:
        with self._lock:
            self._active = False
            self._reason = None
        automation_logger.info("Automation kill switch RESET")


class AutomationPermissionGuard:
    """Enforces kill switch, risk confirmation, approved directories, and app allowlists."""

    def __init__(
        self,
        settings: Settings,
        kill_switch: AutomationKillSwitch | None = None,
    ) -> None:
        self._settings = settings
        self._kill_switch = kill_switch or AutomationKillSwitch(
            active=not settings.ghost_automation_enabled,
            reason=None if settings.ghost_automation_enabled else "Disabled in settings",
        )

    @property
    def kill_switch(self) -> AutomationKillSwitch:
        return self._kill_switch

    def check_action(
        self,
        action: str,
        *,
        risk_level: RiskLevel | None = None,
        confirmed: bool = False,
    ) -> ActionPermissionPolicy:
        """Verify kill switch and confirmation rules before running an action."""
        if not self._settings.ghost_automation_enabled:
            raise AutomationDisabledError(
                "Automation is disabled via GHOST_AUTOMATION_ENABLED=false.",
                action=action,
            )
        if self._kill_switch.is_active:
            reason = self._kill_switch.reason or "Kill switch active"
            raise AutomationDisabledError(
                f"Automation blocked by kill switch: {reason}",
                action=action,
            )

        policy = DEFAULT_ACTION_POLICIES.get(
            action,
            ActionPermissionPolicy(
                action=action,
                risk_level=risk_level or "high",
                description="Custom automation action",
                always_require_confirmation=(risk_level or "high") == "high",
            ),
        )
        effective_risk = risk_level or policy.risk_level

        if effective_risk == "high" or policy.always_require_confirmation:
            if not confirmed:
                raise AutomationPermissionError(
                    f"Confirmation required before executing high-risk action '{action}'.",
                    action=action,
                    status="confirmation_required",
                )
        elif (
            effective_risk == "medium"
            and self._settings.ghost_automation_require_medium_confirmation
            and not confirmed
        ):
            raise AutomationPermissionError(
                f"Confirmation required for medium-risk action '{action}'.",
                action=action,
                status="confirmation_required",
            )

        return policy

    def resolve_approved_output_path(
        self,
        raw_filename: str,
        *,
        subdir: str,
    ) -> Path:
        """Resolve a safe output path inside the approved automation directory and allowed roots."""
        clean_name = Path(raw_filename).name
        if not clean_name or clean_name in (".", ".."):
            raise AutomationPermissionError(
                f"Invalid output filename '{raw_filename}'.",
                action="path_validation",
            )

        base_dir = self._settings.ghost_automation_dir.expanduser().resolve() / subdir
        allowed_roots = [root.resolve() for root in self._settings.allowed_roots]
        if not any(base_dir.is_relative_to(root) for root in allowed_roots):
            raise AutomationPermissionError(
                f"Automation output directory '{base_dir}' is outside approved roots.",
                action="path_validation",
            )

        base_dir.mkdir(parents=True, exist_ok=True)
        resolved = (base_dir / clean_name).resolve()
        if not resolved.is_relative_to(base_dir):
            raise AutomationPermissionError(
                f"Path traversal blocked for '{raw_filename}'.",
                action="path_validation",
            )
        return resolved

    def validate_approved_app(self, app_name: str) -> str:
        """Ensure only explicitly approved non-shell applications can be launched."""
        normalized = app_name.strip().lower()
        if not normalized:
            raise AutomationPermissionError("Application name cannot be empty.", action="application_open")

        stem = Path(normalized).stem
        if normalized in _BLOCKED_EXECUTABLES or stem in _BLOCKED_EXECUTABLES:
            raise AutomationPermissionError(
                f"Application '{app_name}' is blocked for security reasons.",
                action="application_open",
            )

        approved = {app.strip().lower() for app in self._settings.approved_apps}
        if normalized not in approved and stem not in approved:
            raise AutomationPermissionError(
                f"Application '{app_name}' is not in approved_apps: {sorted(approved)}.",
                action="application_open",
            )
        return normalized
