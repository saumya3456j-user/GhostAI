"""Local CPU-friendly OCR engine powered by RapidOCR with secret redaction."""

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from rapidocr_onnxruntime import RapidOCR

from ghost_ai.config.settings import Settings
from ghost_ai.providers.base import sanitize_error_message
from ghost_ai.vision.base import OCREngine
from ghost_ai.vision.errors import VisionDisabledError, VisionOCRError
from ghost_ai.vision.models import BoundingBox, OCRBlock, OCRLine, OCRResult

_SENSITIVE_KV_RE = re.compile(
    r"(?i)\b(api[_-]?key|password|passwd|secret|token|bearer)\b\s*[:=]\s*\S+"
)


def _redact_ocr_text(text: str) -> str:
    cleaned = sanitize_error_message(text)
    return _SENSITIVE_KV_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", cleaned)


def _detect_language(lines: list[OCRLine]) -> str:
    joined = "".join(line.text for line in lines).strip()
    if not joined:
        return "unknown"
    non_ascii = sum(1 for ch in joined if ord(ch) > 127)
    return "multilingual" if non_ascii > len(joined) * 0.15 else "en"


def _group_lines_into_blocks(lines: list[OCRLine]) -> list[OCRBlock]:
    if not lines:
        return []
    ordered = sorted(lines, key=lambda item: (item.bbox.y, item.bbox.x))
    blocks: list[list[OCRLine]] = [[ordered[0]]]

    for line in ordered[1:]:
        prev = blocks[-1][-1]
        prev_bottom = prev.bbox.y + prev.bbox.height
        vertical_gap = line.bbox.y - prev_bottom
        threshold = max(14, int(max(prev.bbox.height, line.bbox.height) * 1.4))
        if vertical_gap <= threshold:
            blocks[-1].append(line)
        else:
            blocks.append([line])

    grouped: list[OCRBlock] = []
    for grp in blocks:
        min_x = min(item.bbox.x for item in grp)
        min_y = min(item.bbox.y for item in grp)
        max_x = max(item.bbox.x + item.bbox.width for item in grp)
        max_y = max(item.bbox.y + item.bbox.height for item in grp)
        avg_conf = sum(item.confidence for item in grp) / len(grp)
        grouped.append(
            OCRBlock(
                text="\n".join(item.text for item in grp),
                confidence=round(min(1.0, max(0.0, avg_conf)), 4),
                bbox=BoundingBox(
                    x=min_x,
                    y=min_y,
                    width=max(0, max_x - min_x),
                    height=max(0, max_y - min_y),
                ),
                line_count=len(grp),
            )
        )
    return grouped


class RapidOCREngine(OCREngine):
    """Extracts text lines, grouped blocks, bounding boxes, and confidence scores locally."""

    engine_name = "rapidocr"

    def __init__(
        self,
        settings: Settings,
        *,
        ocr_callable: Callable[[Any], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._ocr_callable = ocr_callable

    def _get_engine(self) -> Callable[[Any], Any]:
        if self._ocr_callable is None:
            self._ocr_callable = RapidOCR()
        return self._ocr_callable

    def _run_sync(self, image_path: Path) -> OCRResult:
        if not image_path.exists() or not image_path.is_file():
            raise VisionOCRError(f"Screenshot file does not exist: '{image_path}'.")

        size_bytes = image_path.stat().st_size
        max_bytes = int(self._settings.ghost_vision_max_image_mb * 1024 * 1024)
        if size_bytes <= 0 or size_bytes > max_bytes:
            raise VisionOCRError(
                f"Screenshot size ({size_bytes} bytes) is invalid or exceeds {max_bytes} bytes."
            )

        try:
            with Image.open(image_path) as img:
                rgb = img.convert("RGB")
                arr = np.array(rgb)
        except (UnidentifiedImageError, OSError) as exc:
            raise VisionOCRError(f"Failed to read image '{image_path.name}': {exc}") from exc

        try:
            engine = self._get_engine()
            raw_output = engine(arr)
            raw_items = raw_output[0] if isinstance(raw_output, tuple) else raw_output
        except Exception as exc:
            raise VisionOCRError(f"RapidOCR execution failed: {exc}") from exc

        lines: list[OCRLine] = []
        for item in raw_items or []:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            pts, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            redacted = _redact_ocr_text(text)
            xs = [round(float(p[0])) for p in pts]
            ys = [round(float(p[1])) for p in pts]
            min_x, max_x = max(0, min(xs)), max(0, max(xs))
            min_y, max_y = max(0, min(ys)), max(0, max(ys))
            lines.append(
                OCRLine(
                    text=redacted,
                    confidence=round(min(1.0, max(0.0, conf)), 4),
                    bbox=BoundingBox(
                        x=min_x,
                        y=min_y,
                        width=max(0, max_x - min_x),
                        height=max(0, max_y - min_y),
                    ),
                )
            )

        blocks = _group_lines_into_blocks(lines)
        full_text = "\n".join(block.text for block in blocks)
        return OCRResult(
            engine=self.engine_name,
            language=_detect_language(lines),
            lines=lines,
            blocks=blocks,
            full_text=full_text,
        )

    async def extract_text(self, image_path: Path) -> OCRResult:
        if not self._settings.ghost_vision_enabled or not self._settings.ghost_ocr_enabled:
            raise VisionDisabledError(
                "OCR is disabled in configuration.",
                action="screen_read_text",
            )
        return await asyncio.to_thread(self._run_sync, image_path)
