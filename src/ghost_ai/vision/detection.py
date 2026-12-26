"""Hybrid element detector prioritizing Browser DOM and Windows UIA before CV."""

import asyncio
from pathlib import Path

import cv2
from playwright.async_api import Error as PlaywrightError

from ghost_ai.automation.browser import PlaywrightBrowserAdapter
from ghost_ai.automation.desktop import WindowsDesktopAdapter
from ghost_ai.automation.errors import AutomationError
from ghost_ai.vision.base import ElementDetector
from ghost_ai.vision.models import BoundingBox, OCRResult, VisualElement

_UIA_TYPE_MAP = {
    "button": "button",
    "edit": "text_field",
    "document": "text_field",
    "checkbox": "checkbox",
    "radiobutton": "radio_button",
    "menu": "menu",
    "menuitem": "menu",
    "window": "window",
    "pane": "dialog",
    "hyperlink": "link",
    "image": "icon",
}

_DOM_QUERY_JS = """
(maxItems) => {
  const selectors = 'button, a, input, textarea, select, [role="button"], [role="textbox"], [role="checkbox"], [role="radio"], [role="dialog"], [role="menuitem"]';
  const nodes = Array.from(document.querySelectorAll(selectors)).slice(0, maxItems);
  return nodes.map((el) => {
    const rect = el.getBoundingClientRect();
    const tag = el.tagName.toLowerCase();
    const inputType = (el.getAttribute('type') || '').toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    let kind = 'ui_element';
    if (tag === 'button' || role === 'button' || inputType === 'submit') kind = 'button';
    else if (tag === 'a') kind = 'link';
    else if (inputType === 'checkbox' || role === 'checkbox') kind = 'checkbox';
    else if (inputType === 'radio' || role === 'radio') kind = 'radio_button';
    else if (tag === 'input' || tag === 'textarea' || tag === 'select' || role === 'textbox') kind = 'text_field';
    else if (role === 'dialog') kind = 'dialog';
    else if (role === 'menuitem') kind = 'menu';
    const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.getAttribute('name') || '').trim().slice(0, 120);
    return {
      type: kind,
      label,
      enabled: !el.disabled,
      bbox: {
        x: Math.max(0, Math.round(rect.left)),
        y: Math.max(0, Math.round(rect.top)),
        width: Math.max(0, Math.round(rect.width)),
        height: Math.max(0, Math.round(rect.height)),
      },
    };
  });
}
"""


class HybridElementDetector(ElementDetector):
    """Combines Browser DOM, Windows UIA, OCR hints, and lightweight OpenCV fallback."""

    def __init__(
        self,
        *,
        browser: PlaywrightBrowserAdapter | None = None,
        desktop: WindowsDesktopAdapter | None = None,
    ) -> None:
        self._browser = browser
        self._desktop = desktop

    async def _detect_browser_dom(self, max_items: int = 40) -> list[VisualElement]:
        if self._browser is None:
            return []
        pages = getattr(self._browser, "_pages", [])
        if not pages:
            return []
        active_idx = min(getattr(self._browser, "_active_index", 0), len(pages) - 1)
        page = pages[active_idx]
        if getattr(page, "is_closed", lambda: False)():
            return []

        try:
            raw_items = await page.evaluate(_DOM_QUERY_JS, max_items)
        except (PlaywrightError, RuntimeError, TimeoutError):
            return []

        elements: list[VisualElement] = []
        for item in raw_items or []:
            bbox_raw = item.get("bbox") or {}
            elements.append(
                VisualElement(
                    type=str(item.get("type", "ui_element")),
                    label=str(item.get("label", "")),
                    source="browser_dom",
                    confidence=1.0,
                    bbox=BoundingBox(
                        x=int(bbox_raw.get("x", 0)),
                        y=int(bbox_raw.get("y", 0)),
                        width=int(bbox_raw.get("width", 0)),
                        height=int(bbox_raw.get("height", 0)),
                    ),
                    enabled=bool(item.get("enabled", True)),
                )
            )
        return elements

    def _detect_windows_uia(self, window_title: str | None) -> list[VisualElement]:
        if self._desktop is None:
            return []

        elements: list[VisualElement] = []
        try:
            windows = self._desktop.get_window_info(title_query=window_title, limit=5)
            for win in windows:
                rect = win.rectangle or {}
                elements.append(
                    VisualElement(
                        type="window",
                        label=win.title,
                        source="windows_uia",
                        confidence=0.98,
                        bbox=(
                            BoundingBox(
                                x=max(0, int(rect.get("left", 0))),
                                y=max(0, int(rect.get("top", 0))),
                                width=max(0, int(rect.get("right", 0)) - int(rect.get("left", 0))),
                                height=max(0, int(rect.get("bottom", 0)) - int(rect.get("top", 0))),
                            )
                            if rect
                            else None
                        ),
                        enabled=win.is_enabled,
                        metadata={"class_name": win.class_name},
                    )
                )

            target_title = window_title or (windows[0].title if windows else None)
            if target_title:
                ui_items = self._desktop.read_ui_elements(target_title, max_elements=30)
                for item in ui_items:
                    mapped = _UIA_TYPE_MAP.get(item.control_type.lower(), "ui_element")
                    rect = item.rectangle or {}
                    elements.append(
                        VisualElement(
                            type=mapped,
                            label=item.name or item.automation_id,
                            source="windows_uia",
                            confidence=0.95,
                            bbox=(
                                BoundingBox(
                                    x=max(0, int(rect.get("left", 0))),
                                    y=max(0, int(rect.get("top", 0))),
                                    width=max(0, int(rect.get("right", 0)) - int(rect.get("left", 0))),
                                    height=max(0, int(rect.get("bottom", 0)) - int(rect.get("top", 0))),
                                )
                                if rect
                                else None
                            ),
                            enabled=item.is_enabled,
                            metadata={"automation_id": item.automation_id},
                        )
                    )
        except AutomationError:
            return elements
        return elements

    def _detect_ocr_elements(self, ocr_result: OCRResult | None) -> list[VisualElement]:
        if ocr_result is None:
            return []
        elements: list[VisualElement] = []
        for line in ocr_result.lines[:30]:
            elements.append(
                VisualElement(
                    type="text_region",
                    label=line.text,
                    source="ocr",
                    confidence=line.confidence,
                    bbox=line.bbox,
                )
            )
        return elements

    def _detect_cv_contours(self, image_path: Path | None, *, max_regions: int = 15) -> list[VisualElement]:
        if image_path is None or not image_path.exists():
            return []
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return []
        edges = cv2.Canny(img, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: list[VisualElement] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 24 or h < 16 or w * h < 450:
                continue
            kind = "icon" if (w <= 64 and h <= 64) else "ui_region"
            regions.append(
                VisualElement(
                    type=kind,
                    label="",
                    source="visual_cv",
                    confidence=0.55,
                    bbox=BoundingBox(x=int(x), y=int(y), width=int(w), height=int(h)),
                )
            )
            if len(regions) >= max_regions:
                break
        return regions

    async def detect(
        self,
        image_path: Path | None = None,
        *,
        ocr_result: OCRResult | None = None,
        window_title: str | None = None,
        include_cv_fallback: bool = True,
    ) -> list[VisualElement]:
        """Collect structured DOM and UIA elements first, using CV fallback only when needed."""
        dom_elements = await self._detect_browser_dom()
        uia_elements = await asyncio.to_thread(self._detect_windows_uia, window_title)

        elements: list[VisualElement] = []
        elements.extend(dom_elements)
        elements.extend(uia_elements)
        elements.extend(self._detect_ocr_elements(ocr_result))

        # Only run OpenCV visual region detection if structured DOM/UIA did not expose controls.
        if include_cv_fallback and not dom_elements and not uia_elements:
            cv_elements = await asyncio.to_thread(self._detect_cv_contours, image_path)
            elements.extend(cv_elements)

        return elements
