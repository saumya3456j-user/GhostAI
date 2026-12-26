"""Structured Pydantic models for screenshots, OCR, visual elements, and screen analysis."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from ghost_ai.memory.store import utc_now_iso

ElementSource = Literal["browser_dom", "windows_uia", "ocr", "visual_cv"]


class BoundingBox(BaseModel):
    """Axis-aligned screen or image bounding box in pixels."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)


class OCRLine(BaseModel):
    """Single OCR-recognized line of text with bounding box and confidence."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox


class OCRBlock(BaseModel):
    """Vertically grouped OCR lines representing a logical paragraph or UI region."""

    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    line_count: int = Field(ge=1)


class OCRResult(BaseModel):
    """Complete structured OCR output for a screenshot."""

    engine: str
    language: str = "unknown"
    lines: list[OCRLine] = Field(default_factory=list)
    blocks: list[OCRBlock] = Field(default_factory=list)
    full_text: str = ""


class VisualElement(BaseModel):
    """Normalized UI element discovered via DOM, Windows UIA, OCR, or visual CV."""

    type: str
    label: str = ""
    source: ElementSource
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox | None = None
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class MonitorInfo(BaseModel):
    """Display monitor geometry reported by MSS."""

    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool = False


class ScreenshotInfo(BaseModel):
    """Validated screenshot metadata stored locally and indexed in MongoDB."""

    screenshot_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    file_path: str
    capture_source: Literal["browser", "desktop"]
    monitor_index: int | None = None
    window_title: str | None = None
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    size_bytes: int = Field(gt=0)
    sha256: str
    deduplicated: bool = False
    timestamp: str = Field(default_factory=utc_now_iso)


class ScreenAnalysis(BaseModel):
    """Unified structured representation of the current screen state."""

    analysis_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    screen_id: str
    screenshot_id: str
    application: str = "Unknown"
    visible_text: list[str] = Field(default_factory=list)
    ocr: OCRResult | None = None
    elements: list[VisualElement] = Field(default_factory=list)
    analysis_summary: str = ""
    vlm_provider: str | None = None
    vlm_model: str | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
