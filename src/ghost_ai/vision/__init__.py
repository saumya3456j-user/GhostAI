"""Read-only Visual Intelligence Engine for Ghost AI."""

from dataclasses import dataclass

from ghost_ai.automation.browser import PlaywrightBrowserAdapter
from ghost_ai.automation.desktop import WindowsDesktopAdapter
from ghost_ai.automation.permissions import AutomationPermissionGuard
from ghost_ai.config.settings import Settings
from ghost_ai.memory.store import MemoryStore
from ghost_ai.providers.manager import ProviderManager
from ghost_ai.vision.analyzer import VisionAnalyzer
from ghost_ai.vision.base import ElementDetector, OCREngine, ScreenCaptureService
from ghost_ai.vision.capture import MSSScreenCaptureService
from ghost_ai.vision.detection import HybridElementDetector
from ghost_ai.vision.errors import (
    VisionCaptureError,
    VisionDisabledError,
    VisionError,
    VisionOCRError,
    VisionPermissionError,
    VisionUnsupportedProviderError,
)
from ghost_ai.vision.models import (
    BoundingBox,
    MonitorInfo,
    OCRBlock,
    OCRLine,
    OCRResult,
    ScreenAnalysis,
    ScreenshotInfo,
    VisualElement,
)
from ghost_ai.vision.ocr import RapidOCREngine
from ghost_ai.vision.tools import register_vision_tools


@dataclass
class VisionSuite:
    """Bundled capture, OCR, element detection, and analyzer services."""

    capture: MSSScreenCaptureService
    ocr: RapidOCREngine
    detector: HybridElementDetector
    analyzer: VisionAnalyzer


def create_vision_suite(
    settings: Settings,
    permission_guard: AutomationPermissionGuard,
    *,
    memory: MemoryStore | None = None,
    browser: PlaywrightBrowserAdapter | None = None,
    desktop: WindowsDesktopAdapter | None = None,
    provider_manager: ProviderManager | None = None,
) -> VisionSuite:
    """Construct a wired read-only Visual Intelligence suite."""
    capture = MSSScreenCaptureService(
        settings,
        permission_guard,
        memory=memory,
        browser=browser,
    )
    ocr = RapidOCREngine(settings)
    detector = HybridElementDetector(browser=browser, desktop=desktop)
    analyzer = VisionAnalyzer(
        settings,
        permission_guard,
        capture,
        ocr,
        detector,
        provider_manager=provider_manager,
        memory=memory,
    )
    return VisionSuite(capture=capture, ocr=ocr, detector=detector, analyzer=analyzer)


__all__ = [
    "BoundingBox",
    "ElementDetector",
    "HybridElementDetector",
    "MSSScreenCaptureService",
    "MonitorInfo",
    "OCRBlock",
    "OCREngine",
    "OCRLine",
    "OCRResult",
    "RapidOCREngine",
    "ScreenAnalysis",
    "ScreenCaptureService",
    "ScreenshotInfo",
    "VisionAnalyzer",
    "VisionCaptureError",
    "VisionDisabledError",
    "VisionError",
    "VisionOCRError",
    "VisionPermissionError",
    "VisionSuite",
    "VisionUnsupportedProviderError",
    "VisualElement",
    "create_vision_suite",
    "register_vision_tools",
]
