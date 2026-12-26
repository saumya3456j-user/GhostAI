"""Registers browser and Windows desktop automation tools into ToolRegistry."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ghost_ai.agent.tools import RegisteredTool, ToolRegistry
from ghost_ai.automation.executor import AutomationExecutor


class _StrictAutomationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BrowserOpenArgs(_StrictAutomationArgs):
    url: str = Field(min_length=1, description="HTTP or HTTPS URL to open.")


class BrowserSearchArgs(_StrictAutomationArgs):
    query: str = Field(min_length=1, max_length=300, description="Search query string.")
    engine: Literal["duckduckgo", "google", "bing"] = "duckduckgo"
    max_results: int = Field(default=5, ge=1, le=10)


class BrowserReadPageArgs(_StrictAutomationArgs):
    max_chars: int = Field(default=8000, ge=200, le=32000)


class BrowserClickArgs(_StrictAutomationArgs):
    target: str = Field(
        min_length=1,
        description="Accessible button/link text, label, or fallback CSS selector.",
    )
    role: str | None = Field(default=None, description="Optional ARIA role such as 'button' or 'link'.")


class BrowserTypeArgs(_StrictAutomationArgs):
    field: str = Field(min_length=1, description="Accessible input label, placeholder, or CSS selector.")
    text: str = Field(description="Text to enter into the input field without submitting.")


class BrowserSubmitFormArgs(_StrictAutomationArgs):
    field: str = Field(min_length=1, description="Accessible input label, placeholder, or CSS selector.")
    text: str = Field(description="Text to fill and submit.")


class BrowserScrollArgs(_StrictAutomationArgs):
    direction: Literal["down", "up"] = "down"
    amount: int = Field(default=600, ge=50, le=5000)


class BrowserScreenshotArgs(_StrictAutomationArgs):
    filename: str | None = Field(default=None, description="Optional PNG filename inside approved folder.")
    full_page: bool = False


class BrowserManageTabsArgs(_StrictAutomationArgs):
    action: Literal["list", "new", "switch", "close"]
    tab_index: int | None = Field(default=None, ge=0)
    url: str | None = None


class BrowserDownloadArgs(_StrictAutomationArgs):
    target: str = Field(min_length=1, description="Accessible link/button text triggering the download.")
    filename: str | None = None


class ApplicationListArgs(_StrictAutomationArgs):
    limit: int = Field(default=30, ge=1, le=200)


class ApplicationNameArgs(_StrictAutomationArgs):
    app_name: str = Field(min_length=1, description="Approved application name (e.g. 'notepad', 'calc').")


class WindowInfoArgs(_StrictAutomationArgs):
    title_query: str | None = None
    limit: int = Field(default=20, ge=1, le=100)


class DesktopReadUIArgs(_StrictAutomationArgs):
    window_title: str = Field(min_length=1)
    max_elements: int = Field(default=40, ge=1, le=150)


class DesktopClickArgs(_StrictAutomationArgs):
    window_title: str = Field(min_length=1)
    control_title: str = Field(min_length=1)
    control_type: str | None = None


class DesktopTypeArgs(_StrictAutomationArgs):
    window_title: str = Field(min_length=1)
    control_title: str = Field(min_length=1)
    text: str


class DesktopScreenshotArgs(_StrictAutomationArgs):
    filename: str | None = None


class DesktopCoordinateClickArgs(_StrictAutomationArgs):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    button: Literal["left", "right"] = "left"


def _dump(result: Any) -> Any:
    if isinstance(result, list):
        return [item.model_dump() if hasattr(item, "model_dump") else item for item in result]
    return result.model_dump() if hasattr(result, "model_dump") else result


def register_automation_tools(
    registry: ToolRegistry,
    executor: AutomationExecutor,
    *,
    timeout_seconds: float = 20.0,
) -> ToolRegistry:
    """Register safe, schema-validated browser and desktop tools into ToolRegistry."""
    guard = executor.permission_guard

    def _register(
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Any,
        *,
        risk_level: Literal["low", "medium", "high"],
        requires_confirmation: bool = False,
    ) -> None:
        registry.register(
            RegisteredTool(
                name=name,
                description=description,
                args_model=args_model,
                handler=handler,
                requires_confirmation=requires_confirmation,
                risk_level=risk_level,
                timeout_seconds=timeout_seconds,
            )
        )

    med_confirm = guard._settings.ghost_automation_require_medium_confirmation

    # --- Browser Tools ---
    async def _browser_open(args: BrowserOpenArgs) -> Any:
        return _dump(
            await executor.run_action(
                "browser_open",
                lambda: executor.browser.open_url(args.url),
                risk_level="medium",
                confirmed=not med_confirm,
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _browser_search(args: BrowserSearchArgs) -> Any:
        return _dump(
            await executor.run_action(
                "browser_search",
                lambda: executor.browser.search(
                    args.query,
                    engine=args.engine,
                    max_results=args.max_results,
                ),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _browser_read_page(args: BrowserReadPageArgs) -> Any:
        return _dump(
            await executor.run_action(
                "browser_read_page",
                lambda: executor.browser.read_page(max_chars=args.max_chars),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _browser_click(args: BrowserClickArgs) -> Any:
        return _dump(
            await executor.run_action(
                "browser_click",
                lambda: executor.browser.click(args.target, role=args.role),
                risk_level="medium",
                confirmed=not med_confirm,
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _browser_type(args: BrowserTypeArgs) -> Any:
        return await executor.run_action(
            "browser_type",
            lambda: executor.browser.type_text(args.field, args.text, submit=False),
            risk_level="medium",
            confirmed=not med_confirm,
            arguments={"field": args.field, "text_len": len(args.text)},
            timeout_seconds=timeout_seconds,
        )

    async def _browser_submit_form(args: BrowserSubmitFormArgs) -> Any:
        return await executor.run_action(
            "browser_submit_form",
            lambda: executor.browser.type_text(args.field, args.text, submit=True),
            risk_level="high",
            confirmed=True,
            arguments={"field": args.field, "text_len": len(args.text)},
            timeout_seconds=timeout_seconds,
        )

    async def _browser_scroll(args: BrowserScrollArgs) -> Any:
        return await executor.run_action(
            "browser_scroll",
            lambda: executor.browser.scroll(direction=args.direction, amount=args.amount),
            risk_level="low",
            arguments=args.model_dump(),
            timeout_seconds=timeout_seconds,
        )

    async def _browser_screenshot(args: BrowserScreenshotArgs) -> Any:
        return _dump(
            await executor.run_action(
                "browser_screenshot",
                lambda: executor.browser.screenshot(
                    filename=args.filename,
                    full_page=args.full_page,
                ),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _browser_manage_tabs(args: BrowserManageTabsArgs) -> Any:
        return await executor.run_action(
            "browser_manage_tabs",
            lambda: executor.browser.manage_tabs(
                args.action,
                tab_index=args.tab_index,
                url=args.url,
            ),
            risk_level="low",
            arguments=args.model_dump(),
            timeout_seconds=timeout_seconds,
        )

    async def _browser_download(args: BrowserDownloadArgs) -> Any:
        return _dump(
            await executor.run_action(
                "browser_download",
                lambda: executor.browser.download_file(args.target, filename=args.filename),
                risk_level="medium",
                confirmed=not med_confirm,
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    _register("browser_open", "Open an HTTP/HTTPS website in Playwright browser.", BrowserOpenArgs, _browser_open, risk_level="medium", requires_confirmation=med_confirm)
    _register("browser_search", "Search the web and return top results.", BrowserSearchArgs, _browser_search, risk_level="low")
    _register("browser_read_page", "Extract visible text from the active browser page.", BrowserReadPageArgs, _browser_read_page, risk_level="low")
    _register("browser_click", "Click a link or button using accessible role/text.", BrowserClickArgs, _browser_click, risk_level="medium", requires_confirmation=med_confirm)
    _register("browser_type", "Type text into a webpage input field without submitting.", BrowserTypeArgs, _browser_type, risk_level="medium", requires_confirmation=med_confirm)
    _register("browser_submit_form", "High-risk: fill and submit a web form (requires confirmation).", BrowserSubmitFormArgs, _browser_submit_form, risk_level="high", requires_confirmation=True)
    _register("browser_scroll", "Scroll the active browser page up or down.", BrowserScrollArgs, _browser_scroll, risk_level="low")
    _register("browser_screenshot", "Capture a browser screenshot to an approved directory.", BrowserScreenshotArgs, _browser_screenshot, risk_level="low")
    _register("browser_manage_tabs", "List, open, switch, or close browser tabs.", BrowserManageTabsArgs, _browser_manage_tabs, risk_level="low")
    _register("browser_download", "Download a file via a link into an approved directory.", BrowserDownloadArgs, _browser_download, risk_level="medium", requires_confirmation=med_confirm)

    # --- Windows Desktop & Application Tools ---
    async def _app_list(args: ApplicationListArgs) -> Any:
        return _dump(
            await executor.run_action(
                "application_list",
                lambda: executor.desktop.list_applications(limit=args.limit),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _app_status(args: ApplicationNameArgs) -> Any:
        return await executor.run_action(
            "application_status",
            lambda: executor.desktop.get_application_status(args.app_name),
            risk_level="low",
            arguments=args.model_dump(),
            timeout_seconds=timeout_seconds,
        )

    async def _app_open(args: ApplicationNameArgs) -> Any:
        return await executor.run_action(
            "application_open",
            lambda: executor.desktop.open_application(args.app_name),
            risk_level="medium",
            confirmed=not med_confirm,
            arguments=args.model_dump(),
            timeout_seconds=timeout_seconds,
        )

    async def _window_info(args: WindowInfoArgs) -> Any:
        return _dump(
            await executor.run_action(
                "application_get_window_info",
                lambda: executor.desktop.get_window_info(
                    title_query=args.title_query,
                    limit=args.limit,
                ),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _desktop_read_ui(args: DesktopReadUIArgs) -> Any:
        return _dump(
            await executor.run_action(
                "desktop_read_ui",
                lambda: executor.desktop.read_ui_elements(
                    args.window_title,
                    max_elements=args.max_elements,
                ),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _desktop_click(args: DesktopClickArgs) -> Any:
        return await executor.run_action(
            "desktop_click",
            lambda: executor.desktop.click_element(
                args.window_title,
                args.control_title,
                control_type=args.control_type,
            ),
            risk_level="medium",
            confirmed=not med_confirm,
            arguments=args.model_dump(),
            timeout_seconds=timeout_seconds,
        )

    async def _desktop_type(args: DesktopTypeArgs) -> Any:
        return await executor.run_action(
            "desktop_type",
            lambda: executor.desktop.type_text(
                args.window_title,
                args.control_title,
                args.text,
            ),
            risk_level="medium",
            confirmed=not med_confirm,
            arguments={"window_title": args.window_title, "control_title": args.control_title},
            timeout_seconds=timeout_seconds,
        )

    async def _desktop_screenshot(args: DesktopScreenshotArgs) -> Any:
        return _dump(
            await executor.run_action(
                "desktop_screenshot",
                lambda: executor.desktop.take_screenshot(filename=args.filename),
                risk_level="low",
                arguments=args.model_dump(),
                timeout_seconds=timeout_seconds,
            )
        )

    async def _desktop_coord_click(args: DesktopCoordinateClickArgs) -> Any:
        return await executor.run_action(
            "desktop_coordinate_click",
            lambda: executor.desktop.coordinate_click_fallback(
                args.x,
                args.y,
                button=args.button,
            ),
            risk_level="high",
            confirmed=True,
            arguments=args.model_dump(),
            timeout_seconds=timeout_seconds,
        )

    _register("application_list", "List running local applications.", ApplicationListArgs, _app_list, risk_level="low")
    _register("application_status", "Check if a local application is running and list its windows.", ApplicationNameArgs, _app_status, risk_level="low")
    _register("application_open", "Launch an explicitly approved Windows application.", ApplicationNameArgs, _app_open, risk_level="medium", requires_confirmation=med_confirm)
    _register("application_get_window_info", "Inspect open desktop windows and bounds.", WindowInfoArgs, _window_info, risk_level="low")
    _register("desktop_read_ui", "Read accessible UI Automation elements inside a window.", DesktopReadUIArgs, _desktop_read_ui, risk_level="low")
    _register("desktop_click", "Click an accessible UI element inside a window.", DesktopClickArgs, _desktop_click, risk_level="medium", requires_confirmation=med_confirm)
    _register("desktop_type", "Type text into an accessible UI text field.", DesktopTypeArgs, _desktop_type, risk_level="medium", requires_confirmation=med_confirm)
    _register("desktop_screenshot", "Capture a desktop screenshot into an approved directory.", DesktopScreenshotArgs, _desktop_screenshot, risk_level="low")
    _register("desktop_coordinate_click", "High-risk fallback: click screen coordinates (requires confirmation).", DesktopCoordinateClickArgs, _desktop_coord_click, risk_level="high", requires_confirmation=True)

    return registry
