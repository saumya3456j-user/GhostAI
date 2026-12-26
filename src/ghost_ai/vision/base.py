"""Abstract interfaces for screen capture, OCR, and visual element detection."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from ghost_ai.vision.models import MonitorInfo, OCRResult, ScreenshotInfo, VisualElement


class ScreenCaptureService(ABC):
    """Contract for capturing and validating screen or window screenshots."""

    @abstractmethod
    async def get_monitors(self) -> list[MonitorInfo]:
        """Return available display monitors."""

    @abstractmethod
    async def capture(
        self,
        *,
        source: Literal["desktop", "browser"] = "desktop",
        monitor_index: int = 1,
        active_window: bool = False,
        filename: str | None = None,
        deduplicate: bool = True,
    ) -> ScreenshotInfo:
        """Capture a screenshot, validate it, save locally, and store metadata."""

    @abstractmethod
    async def get_screenshot(self, screenshot_id: str) -> ScreenshotInfo | None:
        """Retrieve stored screenshot metadata by ID."""


class OCREngine(ABC):
    """Contract for local Optical Character Recognition engines."""

    engine_name: str

    @abstractmethod
    async def extract_text(self, image_path: Path) -> OCRResult:
        """Extract text lines, grouped blocks, bounding boxes, and confidence scores."""


class ElementDetector(ABC):
    """Contract for hybrid DOM, Windows UIA, and visual element detection."""

    @abstractmethod
    async def detect(
        self,
        image_path: Path | None = None,
        *,
        ocr_result: OCRResult | None = None,
        window_title: str | None = None,
        include_cv_fallback: bool = True,
    ) -> list[VisualElement]:
        """Detect structured UI elements with source and confidence attribution."""
