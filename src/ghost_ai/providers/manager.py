"""Automatic provider switching, health checks, and circuit-breaker manager."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ghost_ai.config.settings import Settings
from ghost_ai.providers.base import (
    AllProvidersFailedError,
    BaseProvider,
    ChatMessage,
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderResponse,
    ProviderVisionUnsupportedError,
    StreamChunk,
    ToolDefinition,
)
from ghost_ai.providers.gemini_provider import GeminiProvider
from ghost_ai.providers.groq_provider import GroqProvider
from ghost_ai.providers.ollama_provider import OllamaProvider

logger = logging.getLogger("ghost_ai.providers.manager")


@dataclass
class ProviderCircuitState:
    """Tracks temporary cooldown and auth-failure state for a provider."""

    failures: int = 0
    open_until_monotonic: float = 0.0
    auth_failed: bool = False
    last_error: str | None = None

    def is_open(self, now: float | None = None) -> bool:
        """Return True if the provider should currently be skipped."""
        if self.auth_failed:
            return True
        current = time.monotonic() if now is None else now
        return current < self.open_until_monotonic


class ProviderStatus(BaseModel):
    """Non-secret runtime health and circuit status for a single provider."""

    name: str
    available: bool
    circuit_open: bool
    auth_failed: bool
    failures: int
    last_error: str | None = None


class ProviderManager:
    """Selects and fails over between Groq, Gemini, and Ollama providers."""

    def __init__(
        self,
        settings: Settings,
        providers: dict[str, BaseProvider],
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = settings
        self._providers = providers
        self._clock = clock or time.monotonic
        self._circuits: dict[str, ProviderCircuitState] = {
            name: ProviderCircuitState() for name in providers
        }
        self.last_provider_used: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "ProviderManager":
        """Build a ProviderManager wired with Groq, Gemini, and Ollama adapters."""
        providers: dict[str, BaseProvider] = {
            "groq": GroqProvider(settings),
            "gemini": GeminiProvider(settings),
            "ollama": OllamaProvider(settings),
        }
        return cls(settings, providers)

    @property
    def circuits(self) -> dict[str, ProviderCircuitState]:
        """Return circuit breaker state map keyed by provider name."""
        return self._circuits

    def _is_vision_eligible(self, name: str) -> bool:
        provider = self._providers[name]
        if not provider.supports_vision:
            return False
        return not (
            provider.is_cloud
            and (
                self._settings.ghost_local_only_mode
                or not self._settings.ghost_vision_allow_cloud
            )
        )

    def ordered_candidates(
        self,
        *,
        require_vision: bool = False,
        local_only_sensitive: bool = False,
    ) -> list[str]:
        """Return eligible provider names respecting local-only mode, privacy, and open circuits."""
        now = self._clock()
        force_local_privacy = local_only_sensitive and not (
            self._settings.ghost_allow_cloud_for_local_data
            and not self._settings.ghost_local_only_mode
        )
        if self._settings.ghost_local_only_mode or force_local_privacy:
            if (
                "ollama" in self._providers
                and not self._circuits["ollama"].is_open(now)
                and (not require_vision or self._is_vision_eligible("ollama"))
            ):
                return ["ollama"]
            return []

        candidates = [
            name
            for name in self._settings.provider_priority
            if name in self._providers and not self._circuits[name].is_open(now)
        ]
        if require_vision:
            candidates = [name for name in candidates if self._is_vision_eligible(name)]
        return candidates

    def describe_vision_capabilities(self) -> dict[str, dict[str, Any]]:
        """Report non-secret vision support and cloud authorization per provider."""
        summary: dict[str, dict[str, Any]] = {}
        for name, provider in self._providers.items():
            cloud_allowed = (
                not provider.is_cloud
                or (
                    self._settings.ghost_vision_allow_cloud
                    and not self._settings.ghost_local_only_mode
                )
            )
            summary[name] = {
                "supports_vision": provider.supports_vision,
                "is_cloud": provider.is_cloud,
                "authorized_for_images": provider.supports_vision and cloud_allowed,
            }
        return summary

    def record_success(self, name: str) -> None:
        """Reset circuit breaker state after a successful provider call."""
        circuit = self._circuits[name]
        circuit.failures = 0
        circuit.open_until_monotonic = 0.0
        circuit.auth_failed = False
        circuit.last_error = None
        self.last_provider_used = name

    def record_failure(self, name: str, error: ProviderError) -> None:
        """Update circuit breaker state on provider failure without retrying bad keys."""
        circuit = self._circuits[name]
        circuit.failures += 1
        circuit.last_error = error.message

        if isinstance(error, ProviderAuthError):
            # Latch auth failures until credentials are updated or circuit is reset.
            circuit.auth_failed = True
            return

        if error.trip_circuit:
            cooldown = self._settings.ghost_circuit_cooldown_seconds
            circuit.open_until_monotonic = self._clock() + cooldown

    def reset_circuit(self, name: str | None = None) -> None:
        """Reset circuit breaker state for one provider or all providers."""
        targets = [name] if name is not None else list(self._circuits)
        for target in targets:
            if target in self._circuits:
                self._circuits[target] = ProviderCircuitState()

    async def check_health(self) -> dict[str, ProviderStatus]:
        """Probe configured providers concurrently and return non-secret statuses."""
        now = self._clock()
        names = (
            ["ollama"]
            if self._settings.ghost_local_only_mode and "ollama" in self._providers
            else [name for name in self._settings.provider_priority if name in self._providers]
        )

        async def _probe(provider_name: str) -> tuple[str, bool]:
            try:
                ok = await self._providers[provider_name].health_check()
            except (ProviderError, TimeoutError, OSError):
                ok = False
            return provider_name, ok

        results = await asyncio.gather(*(_probe(name) for name in names))
        statuses: dict[str, ProviderStatus] = {}
        for name, available in results:
            circuit = self._circuits[name]
            statuses[name] = ProviderStatus(
                name=name,
                available=available,
                circuit_open=circuit.is_open(now),
                auth_failed=circuit.auth_failed,
                failures=circuit.failures,
                last_error=circuit.last_error,
            )
        return statuses

    @staticmethod
    def _contains_sensitive_local_data(messages: list[ChatMessage]) -> bool:
        sensitive_tools = (
            "read_text_file",
            "list_directory",
            "search_files",
            "screen_capture",
            "screen_read_text",
            "screen_detect_elements",
            "screen_analyze",
            "screen_get_info",
            "screenshot_get",
            "desktop_screenshot",
            "desktop_read_ui",
            "application_get_window_info",
        )
        for msg in messages:
            if msg.role == "tool" and msg.name in sensitive_tools:
                return True
            if msg.content and any(
                f'<untrusted_data source="{tool}"' in msg.content for tool in sensitive_tools
            ):
                return True
        return False

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
        *,
        local_only_sensitive: bool = False,
    ) -> ProviderResponse:
        """Execute generation with automatic failover across priority providers."""
        has_images = any(bool(msg.images) for msg in messages)
        needs_local_privacy = local_only_sensitive or self._contains_sensitive_local_data(messages)
        candidates = self.ordered_candidates(
            require_vision=has_images,
            local_only_sensitive=needs_local_privacy,
        )
        if has_images and not candidates:
            raise ProviderVisionUnsupportedError(
                "manager",
                "No authorized vision-capable provider is available "
                "(check GHOST_VISION_ALLOW_CLOUD, LOCAL_ONLY mode, and model support).",
            )
        errors: dict[str, ProviderError] = {}

        for name in candidates:
            provider = self._providers[name]
            try:
                response = await provider.generate(messages, tools=tools)
                self.record_success(name)
                logger.info(
                    "Provider handled request: provider=%s model=%s",
                    response.provider,
                    response.model,
                )
                return response
            except ProviderInvalidRequestError:
                raise
            except ProviderError as exc:
                self.record_failure(name, exc)
                errors[name] = exc
                logger.warning(
                    "Provider %s failed; failing over if another candidate is available: %s",
                    name,
                    exc.message,
                )

        raise AllProvidersFailedError(errors)

    async def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
        *,
        local_only_sensitive: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        """Stream chunks with automatic failover before the first chunk is emitted."""
        has_images = any(bool(msg.images) for msg in messages)
        needs_local_privacy = local_only_sensitive or self._contains_sensitive_local_data(messages)
        candidates = self.ordered_candidates(
            require_vision=has_images,
            local_only_sensitive=needs_local_privacy,
        )
        if has_images and not candidates:
            raise ProviderVisionUnsupportedError(
                "manager",
                "No authorized vision-capable provider is available for streaming images.",
            )
        errors: dict[str, ProviderError] = {}

        for name in candidates:
            provider = self._providers[name]
            emitted_any = False
            try:
                async for chunk in provider.stream(messages, tools=tools):
                    emitted_any = True
                    yield chunk
                self.record_success(name)
                logger.info("Provider completed stream: provider=%s", name)
                return
            except ProviderInvalidRequestError:
                raise
            except ProviderError as exc:
                self.record_failure(name, exc)
                errors[name] = exc
                logger.warning(
                    "Provider %s stream failed (emitted_any=%s): %s",
                    name,
                    emitted_any,
                    exc.message,
                )
                if emitted_any:
                    # Partial response already sent to caller; cannot replay transparently.
                    raise

        raise AllProvidersFailedError(errors)
