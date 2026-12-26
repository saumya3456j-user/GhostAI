"""VisionAnalyzer combining capture, OCR, DOM/UIA/CV elements, and authorized VLMs."""

from pathlib import Path
from typing import Literal

from ghost_ai.automation.permissions import AutomationPermissionGuard
from ghost_ai.config.settings import Settings
from ghost_ai.db.models import VisionAnalysisDocument
from ghost_ai.memory.store import MemoryStore
from ghost_ai.providers.base import (
    ChatMessage,
    ImageAttachment,
    ProviderError,
    sanitize_error_message,
)
from ghost_ai.providers.manager import ProviderManager
from ghost_ai.vision.base import ElementDetector, OCREngine, ScreenCaptureService
from ghost_ai.vision.errors import VisionDisabledError, VisionPermissionError, vision_logger
from ghost_ai.vision.models import OCRResult, ScreenAnalysis, ScreenshotInfo, VisualElement


class VisionAnalyzer:
    """Produces a structured ScreenAnalysis from capture, OCR, UIA/DOM, and local/authorized VLM."""

    def __init__(
        self,
        settings: Settings,
        permission_guard: AutomationPermissionGuard,
        capture_service: ScreenCaptureService,
        ocr_engine: OCREngine,
        detector: ElementDetector,
        *,
        provider_manager: ProviderManager | None = None,
        memory: MemoryStore | None = None,
    ) -> None:
        self._settings = settings
        self._guard = permission_guard
        self._capture = capture_service
        self._ocr = ocr_engine
        self._detector = detector
        self._providers = provider_manager
        self._memory = memory

    def _infer_application_name(
        self,
        screenshot: ScreenshotInfo,
        elements: list[VisualElement],
    ) -> str:
        if screenshot.capture_source == "browser":
            return "Browser"
        if screenshot.window_title:
            return screenshot.window_title
        for el in elements:
            if el.type == "window" and el.label:
                return el.label
        return "Desktop"

    def _build_deterministic_summary(
        self,
        application: str,
        visible_text: list[str],
        elements: list[VisualElement],
    ) -> str:
        sources = sorted({el.source for el in elements})
        text_preview = ", ".join(visible_text[:6]) if visible_text else "no readable text"
        return (
            f"Application '{application}' screen analyzed "
            f"({len(elements)} elements via {', '.join(sources) or 'none'}; "
            f"visible text preview: {text_preview})."
        )

    async def _run_authorized_vlm(
        self,
        image_path: Path,
        question: str | None,
        visible_text: list[str],
        allow_cloud: bool,
    ) -> tuple[str | None, str | None, str | None]:
        if self._providers is None:
            return None, None, None

        # Enforce strict privacy: never upload screenshots to cloud unless explicitly enabled.
        if allow_cloud and not self._settings.ghost_vision_allow_cloud:
            raise VisionPermissionError(
                "Cloud screenshot upload requested but GHOST_VISION_ALLOW_CLOUD=false.",
                action="screen_analyze",
            )

        candidates = self._providers.ordered_candidates(
            require_vision=True,
            local_only_sensitive=(not allow_cloud),
        )
        if not candidates:
            return None, None, None

        prompt = (
            question
            or "Describe what is visible on this screen concisely without inventing unseen text."
        )
        if visible_text:
            prompt += f"\nOCR preview: {'; '.join(visible_text[:10])}"

        try:
            response = await self._providers.generate(
                [
                    ChatMessage(
                        role="user",
                        content=prompt,
                        images=[ImageAttachment(file_path=str(image_path), mime_type="image/png")],
                    )
                ],
                tools=None,
                local_only_sensitive=(not allow_cloud),
            )
            return (
                sanitize_error_message(response.content.strip()),
                response.provider,
                response.model,
            )
        except ProviderError as exc:
            vision_logger.warning("VLM analysis skipped after provider error: %s", exc.message)
            return None, None, None

    async def analyze(
        self,
        *,
        screenshot_id: str | None = None,
        source: Literal["desktop", "browser"] = "desktop",
        monitor_index: int = 1,
        active_window: bool = False,
        question: str | None = None,
        use_vlm: bool = False,
        allow_cloud: bool = False,
    ) -> ScreenAnalysis:
        """Capture or load a screenshot, run OCR + hybrid detection, and persist ScreenAnalysis."""
        if not self._settings.ghost_vision_enabled:
            raise VisionDisabledError("Visual Intelligence is disabled.", action="screen_analyze")

        if screenshot_id:
            screenshot = await self._capture.get_screenshot(screenshot_id)
            if screenshot is None:
                raise VisionDisabledError(
                    f"Screenshot '{screenshot_id}' was not found.",
                    action="screen_analyze",
                )
        else:
            screenshot = await self._capture.capture(
                source=source,
                monitor_index=monitor_index,
                active_window=active_window,
            )

        image_path = Path(screenshot.file_path)
        ocr_result: OCRResult | None = None
        if self._settings.ghost_ocr_enabled:
            ocr_result = await self._ocr.extract_text(image_path)

        elements = await self._detector.detect(
            image_path,
            ocr_result=ocr_result,
            window_title=screenshot.window_title,
            include_cv_fallback=True,
        )
        visible_text = [line.text for line in ocr_result.lines] if ocr_result else []
        application = self._infer_application_name(screenshot, elements)

        vlm_summary: str | None = None
        vlm_provider: str | None = None
        vlm_model: str | None = None
        if use_vlm:
            vlm_summary, vlm_provider, vlm_model = await self._run_authorized_vlm(
                image_path,
                question,
                visible_text,
                allow_cloud,
            )

        summary = vlm_summary or self._build_deterministic_summary(
            application, visible_text, elements
        )
        analysis = ScreenAnalysis(
            screen_id=screenshot.screenshot_id,
            screenshot_id=screenshot.screenshot_id,
            application=application,
            visible_text=visible_text,
            ocr=ocr_result,
            elements=elements,
            analysis_summary=summary,
            vlm_provider=vlm_provider,
            vlm_model=vlm_model,
        )

        if self._memory is not None:
            await self._memory.save_vision_analysis(
                VisionAnalysisDocument(
                    analysis_id=analysis.analysis_id,
                    screenshot_id=analysis.screenshot_id,
                    application=analysis.application,
                    visible_text=analysis.visible_text,
                    ocr_lines=[line.model_dump() for line in (ocr_result.lines if ocr_result else [])],
                    ocr_language=ocr_result.language if ocr_result else "unknown",
                    elements=[el.model_dump() for el in analysis.elements],
                    analysis_summary=analysis.analysis_summary,
                    vlm_provider=analysis.vlm_provider,
                    vlm_model=analysis.vlm_model,
                )
            )
        return analysis
