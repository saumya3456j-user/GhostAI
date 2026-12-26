"""AI provider abstractions, concrete adapters, and failover manager."""

from ghost_ai.providers.base import (
    AllProvidersFailedError,
    BaseProvider,
    ChatMessage,
    ImageAttachment,
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderTimeoutError,
    ProviderUnavailableError,
    ProviderVisionUnsupportedError,
    StreamChunk,
    ToolCall,
    ToolDefinition,
)
from ghost_ai.providers.gemini_provider import GeminiProvider
from ghost_ai.providers.groq_provider import GroqProvider
from ghost_ai.providers.manager import ProviderCircuitState, ProviderManager, ProviderStatus
from ghost_ai.providers.ollama_provider import OllamaProvider

__all__ = [
    "AllProvidersFailedError",
    "BaseProvider",
    "ChatMessage",
    "GeminiProvider",
    "GroqProvider",
    "ImageAttachment",
    "OllamaProvider",
    "ProviderAuthError",
    "ProviderCircuitState",
    "ProviderError",
    "ProviderInvalidRequestError",
    "ProviderManager",
    "ProviderRateLimitError",
    "ProviderResponse",
    "ProviderStatus",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "ProviderVisionUnsupportedError",
    "StreamChunk",
    "ToolCall",
    "ToolDefinition",
]
