"""Automated tests for Ghost AI computer automation (browser, desktop, permissions, and AgentEngine)."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from ghost_ai.agent import AgentEngine, TaskPlanner, ToolRegistry, create_default_tool_registry
from ghost_ai.api.app import create_app
from ghost_ai.automation import (
    AutomationBlockedError,
    AutomationDisabledError,
    AutomationExecutor,
    AutomationKillSwitch,
    AutomationPermissionError,
    AutomationPermissionGuard,
    AutomationTimeoutError,
    BrowserAutomationError,
    DesktopAutomationError,
    PlaywrightBrowserAdapter,
    WindowsDesktopAdapter,
    register_automation_tools,
)
from ghost_ai.config.settings import Settings
from ghost_ai.memory import MemoryStore
from ghost_ai.providers import (
    BaseProvider,
    ChatMessage,
    ProviderManager,
    ProviderResponse,
    StreamChunk,
    ToolCall,
)


class _FakeLocator:
    def __init__(
        self,
        *,
        count_val: int = 1,
        text: str = "Result Item",
        href: str = "https://example.org/paper",
        children: dict[str, "_FakeLocator"] | None = None,
    ) -> None:
        self._count = count_val
        self._text = text
        self._href = href
        self._children = children or {}
        self.clicked = False
        self.filled_value: str | None = None
        self.pressed_keys: list[str] = []

    @property
    def first(self) -> "_FakeLocator":
        return self

    def nth(self, _idx: int) -> "_FakeLocator":
        return self

    def locator(self, selector: str) -> "_FakeLocator":
        return self._children.get(selector, _FakeLocator(count_val=1))

    async def count(self) -> int:
        return self._count

    async def inner_text(self) -> str:
        return self._text

    async def get_attribute(self, name: str) -> str | None:
        return self._href if name == "href" else None

    async def click(self, timeout: int | None = None) -> None:
        self.clicked = True

    async def fill(self, value: str, timeout: int | None = None) -> None:
        self.filled_value = value

    async def press(self, key: str, timeout: int | None = None) -> None:
        self.pressed_keys.append(key)


class _FakeDownload:
    def __init__(self, filename: str = "report.pdf", data: bytes = b"%PDF-1.4") -> None:
        self.suggested_filename = filename
        self._data = data

    async def save_as(self, path: str) -> None:
        Path(path).write_bytes(self._data)


class _FakeDownloadContext:
    def __init__(self, download: _FakeDownload) -> None:
        self.value = asyncio.sleep(0, result=download)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakePage:
    def __init__(self, *, html: str = "<html><body><a href='https://a.test'>Paper 1</a></body></html>") -> None:
        self.url = "about:blank"
        self._title = "Example Page"
        self._body_text = "AI Research Paper 1\nAI Research Paper 2"
        self._html = html
        self.viewport_size = {"width": 1280, "height": 720}
        self.closed = False
        self.timeout_ms: int | None = None
        self.goto_error: Exception | None = None
        self.scrolled: list[tuple[int, int]] = []
        self.mouse = SimpleNamespace(wheel=self._wheel)
        self.locators: dict[str, _FakeLocator] = {
            ".result": _FakeLocator(
                count_val=2,
                text="Latest AI Paper",
                children={"a": _FakeLocator(count_val=1, text="AI Paper Title", href="https://arxiv.org/abs/2601.00001")},
            ),
            "a": _FakeLocator(count_val=3),
        }

    async def _wheel(self, dx: int, dy: int) -> None:
        self.scrolled.append((dx, dy))

    def set_default_timeout(self, timeout_ms: int) -> None:
        self.timeout_ms = timeout_ms

    async def goto(self, url: str, wait_until: str = "domcontentloaded", timeout: int | None = None) -> None:
        if self.goto_error is not None:
            raise self.goto_error
        self.url = url

    async def title(self) -> str:
        return self._title

    async def content(self) -> str:
        return self._html

    async def inner_text(self, _selector: str) -> str:
        return self._body_text

    async def wait_for_load_state(self, _state: str, timeout: int | None = None) -> None:
        return None

    async def bring_to_front(self) -> None:
        return None

    async def screenshot(self, path: str, full_page: bool = False, timeout: int | None = None) -> None:
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\nfake")

    async def close(self) -> None:
        self.closed = True

    def locator(self, selector: str) -> _FakeLocator:
        return self.locators.get(selector, _FakeLocator(count_val=1))

    def get_by_role(self, role: str, name: str = "") -> _FakeLocator:
        return _FakeLocator(count_val=1, text=name)

    def get_by_label(self, label: str) -> _FakeLocator:
        return _FakeLocator(count_val=1, text=label)

    def get_by_placeholder(self, text: str) -> _FakeLocator:
        return _FakeLocator(count_val=1, text=text)

    def get_by_text(self, text: str, exact: bool = False) -> _FakeLocator:
        return _FakeLocator(count_val=1, text=text)

    def expect_download(self, timeout: int | None = None) -> _FakeDownloadContext:
        return _FakeDownloadContext(_FakeDownload())


class _FakeContext:
    def __init__(self, page_factory: Any) -> None:
        self._page_factory = page_factory
        self.closed = False
        self.timeout_ms: int | None = None

    def set_default_timeout(self, timeout_ms: int) -> None:
        self.timeout_ms = timeout_ms

    async def new_page(self) -> _FakePage:
        return self._page_factory()

    async def close(self) -> None:
        self.closed = True


class _FakeBrowser:
    def __init__(self, page_factory: Any) -> None:
        self._page_factory = page_factory
        self.closed = False
        self.launch_kwargs: dict[str, Any] = {}

    async def new_context(self, accept_downloads: bool = True) -> _FakeContext:
        return _FakeContext(self._page_factory)

    async def close(self) -> None:
        self.closed = True


class _FakePlaywrightCM:
    def __init__(self, page: _FakePage | None = None) -> None:
        self.page = page or _FakePage()
        self.browser = _FakeBrowser(lambda: self.page)

    async def start(self) -> Any:
        async def _launch(**kwargs: Any) -> _FakeBrowser:
            self.browser.launch_kwargs = kwargs
            return self.browser

        return SimpleNamespace(chromium=SimpleNamespace(launch=_launch))

    async def __aexit__(self, *_args: object) -> None:
        return None


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    data_dir = tmp_path / "data"
    auto_dir = data_dir / "automation"
    return Settings(
        _env_file=None,
        ghost_allowed_roots=str(tmp_path),
        ghost_data_dir=data_dir,
        ghost_sqlite_path=data_dir / "ghost.db",
        ghost_log_dir=tmp_path / "logs",
        ghost_automation_dir=auto_dir,
        **overrides,
    )


# ---------------------------------------------------------------------------
# 1-7. Browser initialization, navigation, search, extraction, screenshots,
#      invalid requests, timeouts, CAPTCHA anti-bypass
# ---------------------------------------------------------------------------


async def test_browser_lifecycle_navigation_search_and_screenshot(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, ghost_browser_headless=True)
    guard = AutomationPermissionGuard(settings)
    fake_page = _FakePage()
    fake_cm = _FakePlaywrightCM(fake_page)
    browser = PlaywrightBrowserAdapter(settings, guard, playwright_factory=lambda: fake_cm)

    opened = await browser.open_url("https://example.com")
    assert fake_cm.browser.launch_kwargs["headless"] is True
    assert opened.url == "https://example.com"
    assert "AI Research Paper 1" in opened.text

    searched = await browser.search("latest AI research papers", engine="duckduckgo", max_results=5)
    assert "duckduckgo.com" in searched.url
    assert len(searched.results) >= 1
    assert searched.results[0].title == "AI Paper Title"

    read_back = await browser.read_page(max_chars=500)
    assert read_back.title == "Example Page"

    clicked = await browser.click("More info", role="link")
    assert clicked.url == searched.url

    typed = await browser.type_text("Search", "transformers", submit=False)
    assert typed["submitted"] is False

    scrolled = await browser.scroll(direction="down", amount=400)
    assert scrolled["amount"] == 400
    assert fake_page.scrolled == [(0, 400)]

    shot = await browser.screenshot(filename="check.png")
    assert Path(shot.path).exists()
    assert Path(shot.path).is_relative_to(settings.ghost_automation_dir.resolve())

    tabs = await browser.manage_tabs("new", url="https://example.org")
    assert len(tabs["tabs"]) == 2
    assert tabs["active_tab"] == 1

    downloaded = await browser.download_file("Download PDF", filename="paper.pdf")
    assert Path(downloaded.path).exists()
    assert downloaded.size_bytes > 0

    await browser.close()
    assert fake_cm.browser.closed is True


async def test_browser_invalid_requests_timeouts_and_captcha_block(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    guard = AutomationPermissionGuard(settings)
    fake_page = _FakePage()
    browser = PlaywrightBrowserAdapter(
        settings, guard, playwright_factory=lambda: _FakePlaywrightCM(fake_page)
    )

    with pytest.raises(BrowserAutomationError):
        await browser.open_url("file:///C:/Windows/System32/drivers/etc/hosts")

    with pytest.raises(BrowserAutomationError):
        await browser.open_url("javascript:alert(1)")

    with pytest.raises(BrowserAutomationError):
        await browser.search("", engine="duckduckgo")

    # Timeout mapping
    fake_page.goto_error = PlaywrightTimeoutError("Navigation timeout")
    with pytest.raises(AutomationTimeoutError):
        await browser.open_url("https://slow.example.com")

    # CAPTCHA anti-bypass detection
    fake_page.goto_error = None
    fake_page._html = "<html><body><div class='g-recaptcha'>Verify you are human</div></body></html>"
    with pytest.raises(AutomationBlockedError):
        await browser.open_url("https://protected.example.com")

    await browser.close()


# ---------------------------------------------------------------------------
# 8. Permissions, risk levels, blocked shells, and global kill switch
# ---------------------------------------------------------------------------


async def test_permissions_kill_switch_and_app_allowlist(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    kill_switch = AutomationKillSwitch()
    guard = AutomationPermissionGuard(settings, kill_switch=kill_switch)
    browser = PlaywrightBrowserAdapter(
        settings, guard, playwright_factory=lambda: _FakePlaywrightCM()
    )
    desktop = WindowsDesktopAdapter(settings, guard)
    memory = MemoryStore(settings.ghost_sqlite_path)
    executor = AutomationExecutor(settings, guard, browser, desktop, memory=memory)

    # High-risk denied without confirmation
    with pytest.raises(AutomationPermissionError):
        await executor.run_action(
            "browser_submit_form",
            lambda: {"ok": True},
            risk_level="high",
            confirmed=False,
        )

    # Blocked executables never allowed even if someone tries
    with pytest.raises(AutomationPermissionError):
        guard.validate_approved_app("powershell.exe")
    with pytest.raises(AutomationPermissionError):
        guard.validate_approved_app("cmd")
    with pytest.raises(AutomationPermissionError):
        guard.validate_approved_app("unknown_installer")

    # Approved app passes
    assert guard.validate_approved_app("notepad") == "notepad"

    # Global kill switch blocks low-risk action immediately
    kill_switch.activate("Emergency stop")
    with pytest.raises(AutomationDisabledError):
        await executor.run_action(
            "browser_read_page",
            lambda: {"ok": True},
            risk_level="low",
        )

    kill_switch.reset()
    ok = await executor.run_action(
        "browser_read_page",
        lambda: {"ok": True},
        risk_level="low",
    )
    assert ok == {"ok": True}
    logs = await memory.get_audit_logs("automation")
    assert [entry.status for entry in logs] == ["confirmation_required", "denied", "success"]


# ---------------------------------------------------------------------------
# 9 & 10. Desktop adapter initialization, UIA interactions, invalid args
# ---------------------------------------------------------------------------


async def test_desktop_adapter_and_invalid_tool_arguments(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    guard = AutomationPermissionGuard(settings)

    class _FakeControl:
        def __init__(self, name: str, ctype: str) -> None:
            self.element_info = SimpleNamespace(
                name=name,
                control_type=ctype,
                automation_id=f"id_{name.lower()}",
            )
            self.typed: str | None = None
            self.invoked = False

        def is_enabled(self) -> bool:
            return True

        def rectangle(self) -> Any:
            return SimpleNamespace(left=10, top=20, right=110, bottom=60)

        def invoke(self) -> None:
            self.invoked = True

        def set_edit_text(self, text: str) -> None:
            self.typed = text

    edit_ctrl = _FakeControl("Text Editor", "Edit")
    save_btn = _FakeControl("File", "MenuItem")

    class _FakeWindow:
        handle = 12345

        def window_text(self) -> str:
            return "Untitled - Notepad"

        def class_name(self) -> str:
            return "Notepad"

        def is_visible(self) -> bool:
            return True

        def is_enabled(self) -> bool:
            return True

        def rectangle(self) -> Any:
            return SimpleNamespace(left=0, top=0, right=800, bottom=600)

        def descendants(self) -> list[Any]:
            return [save_btn, edit_ctrl]

    class _FakeMSS:
        def __init__(self) -> None:
            self.monitors = [{"left": 0, "top": 0, "width": 1920, "height": 1080}]

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def grab(self, _mon: Any) -> Any:
            return SimpleNamespace(rgb=b"\x00\x00\x00\xff", size=(1, 1), width=1, height=1)

    launched_cmds: list[list[str]] = []

    def fake_popen(cmd: list[str], shell: bool = False) -> Any:
        assert shell is False
        launched_cmds.append(cmd)
        return SimpleNamespace(pid=4321)

    desktop = WindowsDesktopAdapter(
        settings,
        guard,
        desktop_factory=lambda: SimpleNamespace(windows=lambda: [_FakeWindow()]),
        process_iter_fn=lambda _attrs: [SimpleNamespace(info={"pid": 4321, "name": "notepad.exe", "status": "running"})],
        mss_factory=_FakeMSS,
        popen_fn=fake_popen,
        mouse_click_fn=lambda **_kw: None,
    )

    apps = desktop.list_applications(limit=10)
    assert apps[0].name == "notepad.exe"

    status = desktop.get_application_status("notepad")
    assert status["running"] is True
    assert len(status["matching_windows"]) == 1

    launched = desktop.open_application("notepad")
    assert launched["launched"] is True
    assert launched["pid"] == 4321

    elements = desktop.read_ui_elements("Notepad")
    assert len(elements) == 2

    clicked = desktop.click_element("Notepad", "File", control_type="MenuItem")
    assert clicked["clicked"] is True
    assert save_btn.invoked is True

    typed = desktop.type_text("Notepad", "Text Editor", "Hello Ghost AI")
    assert typed["typed_chars"] == len("Hello Ghost AI")
    assert edit_ctrl.typed == "Hello Ghost AI"

    shot = desktop.take_screenshot(filename="desk.png")
    assert Path(shot.path).exists()

    with pytest.raises(DesktopAutomationError):
        desktop.coordinate_click_fallback(-5, 10)

    # ToolRegistry schema validation for desktop tools
    registry = ToolRegistry()
    executor = AutomationExecutor(
        settings,
        guard,
        PlaywrightBrowserAdapter(settings, guard, playwright_factory=lambda: _FakePlaywrightCM()),
        desktop,
    )
    register_automation_tools(registry, executor)

    bad_args = await registry.execute("application_open", {"app_name": "notepad", "shell": True})
    assert bad_args.ok is False
    assert "Invalid tool arguments" in (bad_args.error or "")

    denied_coord = await registry.execute("desktop_coordinate_click", {"x": 100, "y": 100}, confirmed=False)
    assert denied_coord.ok is False
    assert denied_coord.status == "confirmation_required"


# ---------------------------------------------------------------------------
# 11, 12, 13. AgentEngine + ToolRegistry + Background Automation + Cancel + API
# ---------------------------------------------------------------------------


class _ScriptedAutomationProvider(BaseProvider):
    name = "ollama"

    def __init__(self, script: list[ProviderResponse], *, delay: float = 0.0) -> None:
        self._script = list(script)
        self._delay = delay

    async def health_check(self) -> bool:
        return True

    async def generate(self, messages: list[ChatMessage], tools: list[Any] | None = None) -> ProviderResponse:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        return self._script.pop(0) if self._script else ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Done")

    async def stream(self, messages: list[ChatMessage], tools: list[Any] | None = None) -> AsyncIterator[StreamChunk]:
        yield StreamChunk(provider="ollama", model="qwen3.5:4b", delta="Done", done=True)


async def test_agent_engine_background_browser_search_and_cancellation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    guard = AutomationPermissionGuard(settings)
    fake_cm = _FakePlaywrightCM()
    browser = PlaywrightBrowserAdapter(settings, guard, playwright_factory=lambda: fake_cm)
    desktop = WindowsDesktopAdapter(settings, guard)
    memory = MemoryStore(settings.ghost_sqlite_path)
    executor = AutomationExecutor(settings, guard, browser, desktop, memory=memory)

    registry = create_default_tool_registry(settings.allowed_roots)
    register_automation_tools(registry, executor)

    provider = _ScriptedAutomationProvider(
        [
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="",
                tool_calls=[
                    ToolCall(
                        id="b1",
                        name="browser_search",
                        arguments={"query": "latest AI research papers", "engine": "duckduckgo", "max_results": 5},
                    )
                ],
            ),
            ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="Top AI paper found: AI Paper Title (https://arxiv.org/abs/2601.00001).",
            ),
        ]
    )
    engine = AgentEngine(
        ProviderManager(settings, {"ollama": provider}),
        registry,
        planner=TaskPlanner(enable_llm_planning=False),
        memory=memory,
        settings=settings,
    )

    bg = await engine.submit_background_task(
        "Open a browser, search for the latest AI research papers and summarize the first five results."
    )
    for _ in range(40):
        current = await engine.get_task(bg.task_id)
        if current and current.status in ("completed", "failed"):
            break
        await asyncio.sleep(0.02)

    completed = await engine.get_task(bg.task_id)
    assert completed is not None
    assert completed.status == "completed"
    assert completed.tool_calls[0].tool_name == "browser_search"
    assert completed.tool_calls[0].ok is True
    assert "AI Paper Title" in (completed.final_result or "")

    # Cancellation during slow automation task
    slow_provider = _ScriptedAutomationProvider(
        [ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Never reached")],
        delay=0.5,
    )
    slow_engine = AgentEngine(
        ProviderManager(settings, {"ollama": slow_provider}),
        registry,
        planner=TaskPlanner(enable_llm_planning=False),
        memory=memory,
        settings=settings,
    )
    slow_bg = await slow_engine.submit_background_task("Search web slowly")
    await asyncio.sleep(0.05)
    cancelled = await slow_engine.cancel_task(slow_bg.task_id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"

    await executor.shutdown()


def test_fastapi_automation_kill_switch_endpoints(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    guard = AutomationPermissionGuard(settings)
    executor = AutomationExecutor(
        settings,
        guard,
        PlaywrightBrowserAdapter(settings, guard, playwright_factory=lambda: _FakePlaywrightCM()),
        WindowsDesktopAdapter(settings, guard),
    )
    app = create_app(
        settings=settings,
        provider_manager=ProviderManager(settings, {"ollama": _ScriptedAutomationProvider([])}),
        automation_executor=executor,
        memory=MemoryStore(settings.ghost_sqlite_path),
    )

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        headers = {"X-Ghost-Token": app.state.auth_token}
        st = client.get("/automation/status", headers=headers)
        assert st.status_code == 200
        assert st.json()["kill_switch_active"] is False
        assert st.json()["registered_tools_count"] == 30

        killed = client.post("/automation/kill?reason=Safety+check", headers=headers)
        assert killed.status_code == 200
        assert killed.json()["kill_switch_active"] is True

        resumed = client.post("/automation/resume", headers=headers)
        assert resumed.status_code == 200
        assert resumed.json()["kill_switch_active"] is False
