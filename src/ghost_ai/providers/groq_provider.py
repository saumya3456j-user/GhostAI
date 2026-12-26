"""Groq online AI provider adapter using the official groq Python SDK."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import groq
import httpx

from ghost_ai.config.settings import Settings
from ghost_ai.providers.base import (
    BaseProvider,
    ChatMessage,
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
    normalize_tool_definitions,
    sanitize_error_message,
)


def _safe_json_loads(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw}


class GroqProvider(BaseProvider):
    """Adapter for Groq cloud inference (primary online provider)."""

    name = "groq"
    is_cloud = True

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._client = client

    @property
    def supports_vision(self) -> bool:
        model = self._settings.ghost_groq_model.lower()
        return "llama-4" in model or "vision" in model

    def _secret_values(self) -> list[str]:
        if self._settings.groq_api_key is None:
            return []
        return [self._settings.groq_api_key.get_secret_value()]

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._settings.groq_api_key is None:
            raise ProviderAuthError(self.name, "GROQ_API_KEY is not configured.")
        api_key = self._settings.groq_api_key.get_secret_value().strip()
        if not api_key:
            raise ProviderAuthError(self.name, "GROQ_API_KEY is empty.")
        self._client = groq.AsyncGroq(
            api_key=api_key,
            timeout=self._settings.ghost_request_timeout_seconds,
            max_retries=0,
        )
        return self._client

    def _build_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "assistant" and msg.tool_calls:
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
                payload.append(entry)
            elif msg.role == "tool":
                entry = {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
                if msg.name:
                    entry["name"] = msg.name
                payload.append(entry)
            elif msg.images:
                if not self.supports_vision:
                    raise ProviderVisionUnsupportedError(
                        self.name,
                        f"Groq model '{self._settings.ghost_groq_model}' is text-only and does not support images.",
                    )
                content_parts: list[dict[str, Any]] = []
                if msg.content:
                    content_parts.append({"type": "text", "text": msg.content})
                for img in msg.images:
                    content_parts.append(
                        {"type": "image_url", "image_url": {"url": img.to_data_url()}}
                    )
                payload.append({"role": msg.role, "content": content_parts})
            else:
                payload.append({"role": msg.role, "content": msg.content})
        return payload

    def _build_tools(
        self, tools: list[ToolDefinition | dict[str, Any]] | None
    ) -> list[dict[str, Any]] | None:
        normalized = normalize_tool_definitions(tools)
        if not normalized:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in normalized
        ]

    def _map_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        msg = sanitize_error_message(str(exc), self._secret_values())
        if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
            return ProviderAuthError(
                self.name,
                f"Groq authentication failed: {msg}",
                status_code=getattr(exc, "status_code", 401),
            )
        if isinstance(exc, groq.RateLimitError):
            return ProviderRateLimitError(
                self.name,
                f"Groq rate limit exceeded: {msg}",
                status_code=getattr(exc, "status_code", 429),
            )
        if isinstance(exc, (groq.APITimeoutError, TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
            return ProviderTimeoutError(self.name, f"Groq request timed out: {msg}")
        if isinstance(exc, groq.BadRequestError):
            return ProviderInvalidRequestError(
                self.name,
                f"Groq rejected request: {msg}",
                status_code=getattr(exc, "status_code", 400),
            )
        if isinstance(exc, (groq.APIConnectionError, groq.APIStatusError, httpx.HTTPError)):
            return ProviderUnavailableError(
                self.name,
                f"Groq unavailable: {msg}",
                status_code=getattr(exc, "status_code", None),
            )
        return ProviderUnavailableError(self.name, f"Groq unexpected error: {msg}")

    async def health_check(self) -> bool:
        try:
            client = self._get_client()
        except ProviderError:
            return False

        try:
            timeout = min(5.0, self._settings.ghost_request_timeout_seconds)
            await asyncio.wait_for(client.models.list(), timeout=timeout)
            return True
        except (groq.GroqError, httpx.HTTPError, TimeoutError, OSError):
            return False

    def _is_reasoning_model(self) -> bool:
        model = self._settings.ghost_groq_model.lower()
        return "gpt-oss" in model or "qwen3" in model

    def _completion_kwargs(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._settings.ghost_groq_model,
            "messages": self._build_messages(messages),
            "stream": stream,
            "max_completion_tokens": self._settings.ghost_groq_max_completion_tokens,
        }
        if self._is_reasoning_model() and self._settings.ghost_groq_reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._settings.ghost_groq_reasoning_effort
        formatted_tools = self._build_tools(tools)
        if formatted_tools:
            kwargs["tools"] = formatted_tools
            kwargs["tool_choice"] = "auto"
        return kwargs

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        try:
            client = self._get_client()
            kwargs = self._completion_kwargs(messages, tools, stream=False)

            completion = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        choice = completion.choices[0]
        message = choice.message
        parsed_tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(getattr(message, "tool_calls", None) or []):
            fn = tc.function
            parsed_tool_calls.append(
                ToolCall(
                    id=getattr(tc, "id", None) or f"groq-call-{idx}",
                    name=fn.name,
                    arguments=_safe_json_loads(getattr(fn, "arguments", None)),
                )
            )

        usage_obj = getattr(completion, "usage", None)
        usage = None
        if usage_obj is not None:
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }

        return ProviderResponse(
            provider=self.name,
            model=getattr(completion, "model", None) or self._settings.ghost_groq_model,
            content=getattr(message, "content", None) or "",
            tool_calls=parsed_tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=usage,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        try:
            client = self._get_client()
            kwargs = self._completion_kwargs(messages, tools, stream=True)

            stream_resp = await asyncio.wait_for(
                client.chat.completions.create(**kwargs),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        pending_calls: dict[int, dict[str, str]] = {}
        last_finish_reason: str | None = None
        model_name = self._settings.ghost_groq_model

        try:
            async for chunk in stream_resp:
                if getattr(chunk, "model", None):
                    model_name = chunk.model
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.delta
                text_delta = getattr(delta, "content", None) or ""
                finish_reason = getattr(choice, "finish_reason", None)
                if finish_reason:
                    last_finish_reason = finish_reason

                for tc_delta in getattr(delta, "tool_calls", None) or []:
                    idx = int(getattr(tc_delta, "index", 0))
                    acc = pending_calls.setdefault(
                        idx,
                        {"id": f"groq-call-{idx}", "name": "", "arguments": ""},
                    )
                    if getattr(tc_delta, "id", None):
                        acc["id"] = tc_delta.id
                    fn = getattr(tc_delta, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            acc["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            acc["arguments"] += fn.arguments

                if text_delta:
                    yield StreamChunk(
                        provider=self.name,
                        model=model_name,
                        delta=text_delta,
                        done=False,
                    )
        except Exception as exc:
            raise self._map_error(exc) from exc

        final_tool_calls = [
            ToolCall(
                id=acc["id"],
                name=acc["name"],
                arguments=_safe_json_loads(acc["arguments"]),
            )
            for _, acc in sorted(pending_calls.items())
            if acc["name"]
        ]
        yield StreamChunk(
            provider=self.name,
            model=model_name,
            delta="",
            tool_calls=final_tool_calls,
            done=True,
            finish_reason=last_finish_reason,
        )
