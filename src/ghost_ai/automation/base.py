"""Common abstract interfaces and normalized schemas for browser & desktop automation."""

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field


class BrowserSearchResult(BaseModel):
    """Single extracted search result from a webpage."""

    title: str
    url: str
    snippet: str = ""


class BrowserPageInfo(BaseModel):
    """Normalized webpage snapshot returned by browser operations."""

    url: str
    title: str
    text: str = ""
    links_count: int = 0
    results: list[BrowserSearchResult] = Field(default_factory=list)
    verification: dict[str, Any] | None = None


class BrowserTabInfo(BaseModel):
    """Metadata describing an open browser tab."""

    index: int
    url: str
    title: str
    active: bool = False


class ScreenshotResult(BaseModel):
    """Metadata for a saved screenshot PNG inside an approved directory."""

    path: str
    width: int | None = None
    height: int | None = None
    source: Literal["browser", "desktop"]


class DownloadResult(BaseModel):
    """Metadata for a file downloaded into an approved directory."""

    path: str
    suggested_filename: str
    size_bytes: int


class AppProcessInfo(BaseModel):
    """Non-secret process summary for a running local application."""

    pid: int
    name: str
    status: str | None = None


class WindowInfo(BaseModel):
    """Accessible window metadata returned by the Windows desktop adapter."""

    title: str
    class_name: str = ""
    handle: int | None = None
    is_visible: bool = True
    is_enabled: bool = True
    rectangle: dict[str, int] = Field(default_factory=dict)


class UIElementInfo(BaseModel):
    """Accessible UI element metadata inside an application window."""

    name: str = ""
    control_type: str = ""
    automation_id: str = ""
    is_enabled: bool = True
    rectangle: dict[str, int] = Field(default_factory=dict)


class BrowserAdapter(ABC):
    """Abstract contract for browser automation implementations."""

    @abstractmethod
    async def close(self) -> None:
        """Close browser resources cleanly."""

    @abstractmethod
    async def open_url(self, url: str) -> BrowserPageInfo:
        """Navigate to an HTTP/HTTPS URL and return normalized page info."""

    @abstractmethod
    async def search(self, query: str, *, engine: str = "duckduckgo", max_results: int = 5) -> BrowserPageInfo:
        """Run a web search and return top extracted results."""

    @abstractmethod
    async def read_page(self, *, max_chars: int = 8000) -> BrowserPageInfo:
        """Extract visible text from the active page."""

    @abstractmethod
    async def click(self, target: str, *, role: str | None = None) -> BrowserPageInfo:
        """Click an element preferring accessible roles/text over raw CSS."""

    @abstractmethod
    async def type_text(
        self,
        field: str,
        text: str,
        *,
        submit: bool = False,
    ) -> dict[str, Any]:
        """Fill an input field by accessible label/placeholder/role."""

    @abstractmethod
    async def scroll(self, *, direction: Literal["down", "up"] = "down", amount: int = 600) -> dict[str, Any]:
        """Scroll the active page."""

    @abstractmethod
    async def screenshot(self, *, filename: str | None = None, full_page: bool = False) -> ScreenshotResult:
        """Capture a screenshot into an approved directory."""

    @abstractmethod
    async def manage_tabs(
        self,
        action: Literal["list", "new", "switch", "close"],
        *,
        tab_index: int | None = None,
        url: str | None = None,
    ) -> dict[str, Any]:
        """List, open, switch, or close browser tabs."""

    @abstractmethod
    async def download_file(self, target: str, *, filename: str | None = None) -> DownloadResult:
        """Trigger a download via an accessible link/button into an approved directory."""


class DesktopAdapter(ABC):
    """Abstract contract for Windows desktop & application automation."""

    @abstractmethod
    def list_applications(self, *, limit: int = 50) -> list[AppProcessInfo]:
        """List running local applications."""

    @abstractmethod
    def get_application_status(self, app_name: str) -> dict[str, Any]:
        """Return whether an application is currently running."""

    @abstractmethod
    def open_application(self, app_name: str) -> dict[str, Any]:
        """Launch an approved application without using shell execution."""

    @abstractmethod
    def get_window_info(self, *, title_query: str | None = None, limit: int = 20) -> list[WindowInfo]:
        """Inspect visible desktop windows."""

    @abstractmethod
    def read_ui_elements(self, window_title: str, *, max_elements: int = 40) -> list[UIElementInfo]:
        """Read accessible UI elements from a visible window."""

    @abstractmethod
    def click_element(
        self,
        window_title: str,
        control_title: str,
        *,
        control_type: str | None = None,
    ) -> dict[str, Any]:
        """Click an accessible UI element by name and optional control type."""

    @abstractmethod
    def type_text(
        self,
        window_title: str,
        control_title: str,
        text: str,
    ) -> dict[str, Any]:
        """Type text into an accessible text field."""

    @abstractmethod
    def take_screenshot(self, *, filename: str | None = None) -> ScreenshotResult:
        """Capture a desktop screenshot into an approved directory."""

    @abstractmethod
    def coordinate_click_fallback(
        self,
        x: int,
        y: int,
        *,
        button: Literal["left", "right"] = "left",
    ) -> dict[str, Any]:
        """Controlled coordinate-based click fallback when UIA is unavailable."""
