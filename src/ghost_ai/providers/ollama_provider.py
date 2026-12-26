"""Ollama local offline AI provider adapter using the official ollama Python SDK."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
import ollama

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


class OllamaProvider(BaseProvider):
    """Adapter for local Ollama daemon inference (offline fallback provider)."""

    name = "ollama"
    is_cloud = False

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._client = client

    @property
    def supports_vision(self) -> bool:
        model = self._settings.ghost_ollama_model.lower()
        vision_prefixes = (
            "qwen3.5",
            "qwen2.5vl",
            "qwen3-vl",
            "llava",
            "bakllava",
            "minicpm-v",
            "moondream",
            "llama3.2-vision",
            "gemma3",
        )
        return any(prefix in model for prefix in vision_prefixes)

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = ollama.AsyncClient(
                host=self._settings.ollama_base_url.rstrip("/"),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        return self._client

    def _build_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for msg in messages:
            entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.role == "assistant" and msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == "tool" and msg.name:
                entry["tool_name"] = msg.name
            if msg.images:
                if not self.supports_vision:
                    raise ProviderVisionUnsupportedError(
                        self.name,
                        f"Ollama model '{self._settings.ghost_ollama_model}' does not support vision inputs.",
                    )
                entry["images"] = [img.to_bytes() for img in msg.images]
            payload.append(entry)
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

    def _extract_tool_calls(self, message_obj: Any) -> list[ToolCall]:
        raw_calls = getattr(message_obj, "tool_calls", None)
        if raw_calls is None and isinstance(message_obj, dict):
            raw_calls = message_obj.get("tool_calls")
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls or []):
            fn = getattr(tc, "function", None) if not isinstance(tc, dict) else tc.get("function")
            if fn is None:
                continue
            name = getattr(fn, "name", None) if not isinstance(fn, dict) else fn.get("name")
            args = (
                getattr(fn, "arguments", None)
                if not isinstance(fn, dict)
                else fn.get("arguments")
            )
            if name:
                tool_calls.append(
                    ToolCall(
                        id=f"ollama-call-{idx}",
                        name=str(name),
                        arguments=dict(args or {}),
                    )
                )
        return tool_calls

    def _map_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        msg = sanitize_error_message(str(exc))
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
            return ProviderTimeoutError(self.name, f"Ollama request timed out: {msg}")
        if isinstance(exc, ollama.ResponseError):
            code = getattr(exc, "status_code", None)
            if code in (401, 403):
                return ProviderAuthError(self.name, f"Ollama auth error: {msg}", status_code=code)
            if code == 429:
                return ProviderRateLimitError(
                    self.name, f"Ollama rate limited: {msg}", status_code=code
                )
            if code == 400:
                return ProviderInvalidRequestError(
                    self.name, f"Ollama rejected request: {msg}", status_code=code
                )
            return ProviderUnavailableError(
                self.name, f"Ollama response error: {msg}", status_code=code
            )
        if isinstance(exc, (ollama.RequestError, httpx.HTTPError, OSError)):
            return ProviderUnavailableError(self.name, f"Ollama daemon unreachable: {msg}")
        return ProviderUnavailableError(self.name, f"Ollama unexpected error: {msg}")

    def _model_matches(self, installed_name: str, configured_name: str) -> bool:
        if installed_name == configured_name:
            return True
        return ":" not in configured_name and installed_name.split(":")[0] == configured_name

    async def health_check(self) -> bool:
        try:
            client = self._get_client()
            timeout = min(3.0, self._settings.ghost_request_timeout_seconds)
            listed = await asyncio.wait_for(client.list(), timeout=timeout)
            models = getattr(listed, "models", None)
            if models is None and isinstance(listed, dict):
                models = listed.get("models", [])
            if not models:
                return False
            target = self._settings.ghost_ollama_model
            for model in models:
                name = getattr(model, "model", None) or getattr(model, "name", None)
                if name is None and isinstance(model, dict):
                    name = model.get("model") or model.get("name")
                if name and self._model_matches(str(name), target):
                    return True
            return False
        except (ollama.RequestError, ollama.ResponseError, httpx.HTTPError, TimeoutError, OSError):
            return False

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        formatted_tools = self._build_tools(tools)
        # Force think=False on tool/routing calls for fast local latency on 6 GB VRAM.
        use_think = False if formatted_tools else self._settings.ghost_ollama_think
        try:
            client = self._get_client()
            response = await asyncio.wait_for(
                client.chat(
                    model=self._settings.ghost_ollama_model,
                    messages=self._build_messages(messages),
                    tools=formatted_tools,
                    stream=False,
                    think=use_think,
                    options={"num_ctx": self._settings.ghost_ollama_num_ctx},
                    keep_alive=self._settings.ghost_ollama_keep_alive,
                ),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        message_obj = (
            getattr(response, "message", None)
            if not isinstance(response, dict)
            else response.get("message")
        )
        content = ""
        if message_obj is not None:
            content = (
                getattr(message_obj, "content", None)
                if not isinstance(message_obj, dict)
                else message_obj.get("content")
            ) or ""

        prompt_tokens = getattr(response, "prompt_eval_count", None)
        eval_tokens = getattr(response, "eval_count", None)
        usage = None
        if prompt_tokens is not None or eval_tokens is not None:
            p_tok = int(prompt_tokens or 0)
            e_tok = int(eval_tokens or 0)
            usage = {
                "prompt_tokens": p_tok,
                "completion_tokens": e_tok,
                "total_tokens": p_tok + e_tok,
            }

        model_name = (
            getattr(response, "model", None)
            if not isinstance(response, dict)
            else response.get("model")
        ) or self._settings.ghost_ollama_model
        done_reason = (
            getattr(response, "done_reason", None)
            if not isinstance(response, dict)
            else response.get("done_reason")
        )

        return ProviderResponse(
            provider=self.name,
            model=model_name,
            content=content,
            tool_calls=self._extract_tool_calls(message_obj) if message_obj is not None else [],
            finish_reason=done_reason,
            usage=usage,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        formatted_tools = self._build_tools(tools)
        use_think = False if formatted_tools else self._settings.ghost_ollama_think
        try:
            client = self._get_client()
            stream_resp = await asyncio.wait_for(
                client.chat(
                    model=self._settings.ghost_ollama_model,
                    messages=self._build_messages(messages),
                    tools=formatted_tools,
                    stream=True,
                    think=use_think,
                    options={"num_ctx": self._settings.ghost_ollama_num_ctx},
                    keep_alive=self._settings.ghost_ollama_keep_alive,
                ),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        collected_calls: list[ToolCall] = []
        last_done_reason: str | None = None
        model_name = self._settings.ghost_ollama_model

        try:
            async for chunk in stream_resp:
                chunk_model = (
                    getattr(chunk, "model", None)
                    if not isinstance(chunk, dict)
                    else chunk.get("model")
                )
                if chunk_model:
                    model_name = chunk_model

                message_obj = (
                    getattr(chunk, "message", None)
                    if not isinstance(chunk, dict)
                    else chunk.get("message")
                )
                delta_text = ""
                if message_obj is not None:
                    delta_text = (
                        getattr(message_obj, "content", None)
                        if not isinstance(message_obj, dict)
                        else message_obj.get("content")
                    ) or ""
                    collected_calls.extend(self._extract_tool_calls(message_obj))

                done_reason = (
                    getattr(chunk, "done_reason", None)
                    if not isinstance(chunk, dict)
                    else chunk.get("done_reason")
                )
                if done_reason:
                    last_done_reason = done_reason

                is_done = bool(
                    getattr(chunk, "done", False)
                    if not isinstance(chunk, dict)
                    else chunk.get("done", False)
                )
                if delta_text and not is_done:
                    yield StreamChunk(
                        provider=self.name,
                        model=model_name,
                        delta=delta_text,
                        done=False,
                    )
                elif is_done:
                    yield StreamChunk(
                        provider=self.name,
                        model=model_name,
                        delta=delta_text,
                        tool_calls=collected_calls,
                        done=True,
                        finish_reason=last_done_reason,
                    )
                    return
        except Exception as exc:
            raise self._map_error(exc) from exc

        yield StreamChunk(
            provider=self.name,
            model=model_name,
            delta="",
            tool_calls=collected_calls,
            done=True,
            finish_reason=last_done_reason,
        )
