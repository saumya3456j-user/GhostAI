"""Exceptions and logging channel for Ghost AI Visual Intelligence Engine."""

import logging

from ghost_ai.automation.errors import AutomationError

vision_logger = logging.getLogger("ghost_ai.vision")


class VisionError(AutomationError):
    """Base exception raised by Ghost AI screen capture, OCR, or vision analysis."""

    def __init__(
        self,
        message: str,
        *,
        action: str = "vision",
        status: str = "error",
    ) -> None:
        super().__init__(message, action=action, status=status)


class VisionDisabledError(VisionError):
    """Raised when vision or OCR is disabled in configuration or kill switch."""

    def __init__(self, message: str = "Visual Intelligence is disabled.", *, action: str = "vision") -> None:
        super().__init__(message, action=action, status="denied")


class VisionPermissionError(VisionError):
    """Raised when a vision operation violates privacy, path, or permission rules."""

    def __init__(self, message: str, *, action: str = "vision_permission") -> None:
        super().__init__(message, action=action, status="denied")


class VisionCaptureError(VisionError):
    """Raised when capturing or validating a screen/window screenshot fails."""

    def __init__(self, message: str, *, action: str = "screen_capture") -> None:
        super().__init__(message, action=action, status="error")


class VisionOCRError(VisionError):
    """Raised when OCR extraction fails or encounters an unreadable image."""

    def __init__(self, message: str, *, action: str = "screen_read_text") -> None:
        super().__init__(message, action=action, status="error")


class VisionUnsupportedProviderError(VisionError):
    """Raised when no authorized vision-capable AI provider is available."""

    def __init__(self, message: str, *, action: str = "vision_vlm") -> None:
        super().__init__(message, action=action, status="denied")
