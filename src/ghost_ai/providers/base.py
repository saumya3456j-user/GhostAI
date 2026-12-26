"""Canonical provider-agnostic interfaces, message schemas, and standardized errors."""

import base64
import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

_KEY_PATTERN = re.compile(r"(gsk_[A-Za-z0-9]{8,}|AIza[0-9A-Za-z\-_]{10,})")


def sanitize_error_message(message: str, secrets: list[str] | None = None) -> str:
    """Redact known secrets and API key patterns from error text."""
    sanitized = message
    for secret in secrets or ():
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return _KEY_PATTERN.sub("[REDACTED]", sanitized)


class ToolCall(BaseModel):
    """Normalized tool invocation emitted by any AI model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolDefinition(BaseModel):
    """Normalized JSON-schema tool declaration shared across all providers."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


def normalize_tool_definitions(
    tools: list[ToolDefinition | dict[str, Any]] | None,
) -> list[ToolDefinition]:
    """Convert ToolDefinition or OpenAI-style function dicts into ToolDefinition objects."""
    if not tools:
        return []

    normalized: list[ToolDefinition] = []
    for tool in tools:
        if isinstance(tool, ToolDefinition):
            normalized.append(tool)
            continue
        if "function" in tool and isinstance(tool["function"], dict):
            fn = tool["function"]
            normalized.append(
                ToolDefinition(
                    name=str(fn["name"]),
                    description=str(fn.get("description", "")),
                    parameters=dict(
                        fn.get("parameters") or {"type": "object", "properties": {}}
                    ),
                )
            )
            continue
        normalized.append(
            ToolDefinition(
                name=str(tool["name"]),
                description=str(tool.get("description", "")),
                parameters=dict(
                    tool.get("parameters") or {"type": "object", "properties": {}}
                ),
            )
        )
    return normalized


class ImageAttachment(BaseModel):
    """Normalized image attachment passed to vision-capable AI providers."""

    mime_type: str = "image/png"
    data_base64: str | None = None
    file_path: str | None = None

    def to_bytes(self) -> bytes:
        """Return raw image bytes from base64 payload or local file path."""
        if self.data_base64:
            return base64.b64decode(self.data_base64)
        if self.file_path:
            return Path(self.file_path).read_bytes()
        raise ValueError("ImageAttachment requires either data_base64 or file_path.")

    def to_base64(self) -> str:
        """Return base64-encoded image string."""
        if self.data_base64:
            return self.data_base64
        return base64.b64encode(self.to_bytes()).decode("ascii")

    def to_data_url(self) -> str:
        """Return an RFC 2397 data URL suitable for OpenAI/Groq multimodal payloads."""
        return f"data:{self.mime_type};base64,{self.to_base64()}"


class ChatMessage(BaseModel):
    """Normalized message shared across Groq, Gemini, and Ollama adapters."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    images: list[ImageAttachment] = Field(default_factory=list)


class ProviderResponse(BaseModel):
    """Normalized non-streaming completion payload returned by any provider."""

    provider: str
    model: str
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


class StreamChunk(BaseModel):
    """Normalized streaming chunk emitted by any provider."""

    provider: str
    model: str
    delta: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    done: bool = False
    finish_reason: str | None = None


class ProviderError(Exception):
    """Base standardized exception raised by all provider adapters."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        retryable: bool = True,
        trip_circuit: bool = True,
        status_code: int | None = None,
    ) -> None:
        self.provider = provider
        self.message = sanitize_error_message(message)
        self.retryable = retryable
        self.trip_circuit = trip_circuit
        self.status_code = status_code
        super().__init__(f"[{provider}] {self.message}")


class ProviderAuthError(ProviderError):
    """Raised when credentials are missing, invalid, or lack permission."""

    def __init__(
        self,
        provider: str,
        message: str = "Authentication failed.",
        *,
        status_code: int | None = 401,
    ) -> None:
        super().__init__(
            provider,
            message,
            retryable=True,
            trip_circuit=True,
            status_code=status_code,
        )


class ProviderRateLimitError(ProviderError):
    """Raised when a provider rejects a request due to rate limits or quota."""

    def __init__(
        self,
        provider: str,
        message: str = "Rate limit or quota exceeded.",
        *,
        status_code: int | None = 429,
    ) -> None:
        super().__init__(
            provider,
            message,
            retryable=True,
            trip_circuit=True,
            status_code=status_code,
        )


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request exceeds the configured timeout."""

    def __init__(
        self,
        provider: str,
        message: str = "Provider request timed out.",
        *,
        status_code: int | None = 408,
    ) -> None:
        super().__init__(
            provider,
            message,
            retryable=True,
            trip_circuit=True,
            status_code=status_code,
        )


class ProviderUnavailableError(ProviderError):
    """Raised on connection failures, server errors, or unreachable local daemons."""

    def __init__(
        self,
        provider: str,
        message: str = "Provider is temporarily unavailable.",
        *,
        status_code: int | None = None,
    ) -> None:
        super().__init__(
            provider,
            message,
            retryable=True,
            trip_circuit=True,
            status_code=status_code,
        )


class ProviderInvalidRequestError(ProviderError):
    """Raised when the request payload itself is rejected as invalid (HTTP 400)."""

    def __init__(
        self,
        provider: str,
        message: str = "Invalid provider request.",
        *,
        status_code: int | None = 400,
    ) -> None:
        super().__init__(
            provider,
            message,
            retryable=False,
            trip_circuit=False,
            status_code=status_code,
        )


class ProviderVisionUnsupportedError(ProviderError):
    """Raised when a provider or model does not support image/vision inputs."""

    def __init__(
        self,
        provider: str,
        message: str = "Configured model does not support vision inputs.",
    ) -> None:
        super().__init__(
            provider,
            message,
            retryable=True,
            trip_circuit=False,
            status_code=None,
        )


class AllProvidersFailedError(ProviderError):
    """Raised when every eligible provider fails or is skipped."""

    def __init__(self, errors: dict[str, ProviderError]) -> None:
        self.errors = errors
        if errors:
            summary = "; ".join(f"{name}: {err.message}" for name, err in errors.items())
        else:
            summary = "No eligible AI providers are available."
        super().__init__(
            "manager",
            f"All providers failed: {summary}",
            retryable=False,
            trip_circuit=False,
        )


class BaseProvider(ABC):
    """Abstract contract implemented by Groq, Gemini, and Ollama adapters."""

    name: str
    is_cloud: bool = True

    @property
    def supports_vision(self) -> bool:
        """Return True if the configured model supports multimodal image inputs."""
        return False

    @abstractmethod
    async def health_check(self) -> bool:
        """Return True when the provider is configured and reachable."""

    @abstractmethod
    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        """Execute a non-streaming generation request."""

    @abstractmethod
    def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Yield standardized streaming chunks for a generation request."""
