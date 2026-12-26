"""Google Gemini secondary online AI provider adapter using google-genai."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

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


def _parse_tool_response_payload(raw: str) -> dict[str, Any]:
    if not raw:
        return {"result": ""}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"result": parsed}
    except json.JSONDecodeError:
        return {"result": raw}


class GeminiProvider(BaseProvider):
    """Adapter for Google Gemini inference via google-genai (secondary online provider)."""

    name = "gemini"
    is_cloud = True

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._settings = settings
        self._client = client

    @property
    def supports_vision(self) -> bool:
        model = self._settings.ghost_gemini_model.lower()
        return not any(x in model for x in ("embedding", "tts", "transcribe", "decision"))

    def _secret_values(self) -> list[str]:
        if self._settings.gemini_api_key is None:
            return []
        return [self._settings.gemini_api_key.get_secret_value()]

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._settings.gemini_api_key is None:
            raise ProviderAuthError(self.name, "GEMINI_API_KEY is not configured.")
        api_key = self._settings.gemini_api_key.get_secret_value().strip()
        if not api_key:
            raise ProviderAuthError(self.name, "GEMINI_API_KEY is empty.")
        timeout_ms = max(1000, int(self._settings.ghost_request_timeout_seconds * 1000))
        self._client = genai.Client(
            api_key=api_key,
            http_options=genai_types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    def _build_contents_and_config(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None,
    ) -> tuple[list[genai_types.Content], genai_types.GenerateContentConfig]:
        system_chunks: list[str] = []
        contents: list[genai_types.Content] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_chunks.append(msg.content)
                continue

            if msg.role == "user":
                user_parts: list[genai_types.Part] = [
                    genai_types.Part.from_text(text=msg.content)
                ]
                if msg.images:
                    if not self.supports_vision:
                        raise ProviderVisionUnsupportedError(
                            self.name,
                            f"Gemini model '{self._settings.ghost_gemini_model}' does not support vision.",
                        )
                    for img in msg.images:
                        user_parts.append(
                            genai_types.Part.from_bytes(
                                data=img.to_bytes(),
                                mime_type=img.mime_type,
                            )
                        )
                contents.append(genai_types.Content(role="user", parts=user_parts))
                continue

            if msg.role == "assistant":
                parts: list[genai_types.Part] = []
                if msg.content:
                    parts.append(genai_types.Part.from_text(text=msg.content))
                for tc in msg.tool_calls:
                    parts.append(
                        genai_types.Part.from_function_call(
                            name=tc.name,
                            args=tc.arguments,
                        )
                    )
                if parts:
                    contents.append(genai_types.Content(role="model", parts=parts))
                continue

            if msg.role == "tool":
                fr_part = genai_types.Part.from_function_response(
                    name=msg.name or "tool",
                    response=_parse_tool_response_payload(msg.content),
                )
                # Combine adjacent tool responses into the same user turn for Gemini.
                if contents and contents[-1].role == "user" and contents[-1].parts and all(
                    getattr(p, "function_response", None) is not None for p in contents[-1].parts
                ):
                    contents[-1].parts.append(fr_part)
                else:
                    contents.append(genai_types.Content(role="user", parts=[fr_part]))

        normalized_tools = normalize_tool_definitions(tools)
        gemini_tools = None
        if normalized_tools:
            declarations = [
                genai_types.FunctionDeclaration(
                    name=tool.name,
                    description=tool.description,
                    parameters_json_schema=tool.parameters,
                )
                for tool in normalized_tools
            ]
            gemini_tools = [genai_types.Tool(function_declarations=declarations)]

        config = genai_types.GenerateContentConfig(
            system_instruction="\n\n".join(system_chunks) if system_chunks else None,
            tools=gemini_tools,
        )
        return contents, config

    def _extract_response_parts(
        self, response: Any
    ) -> tuple[str, list[ToolCall], str | None]:
        candidates = getattr(response, "candidates", None) or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None

        if candidates:
            candidate = candidates[0]
            raw_finish = getattr(candidate, "finish_reason", None)
            finish_reason = str(raw_finish) if raw_finish is not None else None
            content_obj = getattr(candidate, "content", None)
            for idx, part in enumerate(getattr(content_obj, "parts", None) or []):
                part_text = getattr(part, "text", None)
                if part_text:
                    text_parts.append(part_text)
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_calls.append(
                        ToolCall(
                            id=getattr(fc, "id", None) or f"gemini-call-{idx}",
                            name=fc.name,
                            arguments=dict(getattr(fc, "args", None) or {}),
                        )
                    )
        else:
            fallback_text = getattr(response, "text", None)
            if fallback_text:
                text_parts.append(fallback_text)
            for idx, fc in enumerate(getattr(response, "function_calls", None) or []):
                if getattr(fc, "name", None):
                    tool_calls.append(
                        ToolCall(
                            id=getattr(fc, "id", None) or f"gemini-call-{idx}",
                            name=fc.name,
                            arguments=dict(getattr(fc, "args", None) or {}),
                        )
                    )

        return "".join(text_parts), tool_calls, finish_reason

    def _map_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, ProviderError):
            return exc
        msg = sanitize_error_message(str(exc), self._secret_values())
        lower_msg = msg.lower()

        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
            return ProviderTimeoutError(self.name, f"Gemini request timed out: {msg}")

        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            if (
                code in (401, 403)
                or "api_key_invalid" in lower_msg
                or "api key not valid" in lower_msg
                or "permission_denied" in lower_msg
            ):
                return ProviderAuthError(
                    self.name,
                    f"Gemini authentication failed: {msg}",
                    status_code=code,
                )
            if code == 429 or "quota" in lower_msg or "resource_exhausted" in lower_msg:
                return ProviderRateLimitError(
                    self.name,
                    f"Gemini quota or rate limit exceeded: {msg}",
                    status_code=code,
                )
            if code in (408, 504):
                return ProviderTimeoutError(
                    self.name,
                    f"Gemini request timed out: {msg}",
                    status_code=code,
                )
            if code == 400:
                return ProviderInvalidRequestError(
                    self.name,
                    f"Gemini rejected request: {msg}",
                    status_code=code,
                )
            return ProviderUnavailableError(
                self.name,
                f"Gemini unavailable: {msg}",
                status_code=code,
            )

        if isinstance(exc, (httpx.HTTPError, OSError)):
            return ProviderUnavailableError(self.name, f"Gemini network error: {msg}")

        return ProviderUnavailableError(self.name, f"Gemini unexpected error: {msg}")

    async def health_check(self) -> bool:
        try:
            client = self._get_client()
        except ProviderError:
            return False

        try:
            timeout = min(5.0, self._settings.ghost_request_timeout_seconds)
            await asyncio.wait_for(
                client.aio.models.get(model=self._settings.ghost_gemini_model),
                timeout=timeout,
            )
            return True
        except (genai_errors.APIError, httpx.HTTPError, TimeoutError, OSError):
            return False

    async def generate(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        try:
            client = self._get_client()
            contents, config = self._build_contents_and_config(messages, tools)
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self._settings.ghost_gemini_model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        text, tool_calls, finish_reason = self._extract_response_parts(response)
        usage_meta = getattr(response, "usage_metadata", None)
        usage = None
        if usage_meta is not None:
            usage = {
                "prompt_tokens": int(getattr(usage_meta, "prompt_token_count", 0) or 0),
                "completion_tokens": int(getattr(usage_meta, "candidates_token_count", 0) or 0),
                "total_tokens": int(getattr(usage_meta, "total_token_count", 0) or 0),
            }

        return ProviderResponse(
            provider=self.name,
            model=getattr(response, "model_version", None) or self._settings.ghost_gemini_model,
            content=text,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition | dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        try:
            client = self._get_client()
            contents, config = self._build_contents_and_config(messages, tools)
            stream_resp = await asyncio.wait_for(
                client.aio.models.generate_content_stream(
                    model=self._settings.ghost_gemini_model,
                    contents=contents,
                    config=config,
                ),
                timeout=self._settings.ghost_request_timeout_seconds,
            )
        except Exception as exc:
            raise self._map_error(exc) from exc

        collected_calls: list[ToolCall] = []
        last_finish_reason: str | None = None
        model_name = self._settings.ghost_gemini_model

        try:
            async for chunk in stream_resp:
                if getattr(chunk, "model_version", None):
                    model_name = chunk.model_version
                text, chunk_calls, finish_reason = self._extract_response_parts(chunk)
                if finish_reason:
                    last_finish_reason = finish_reason
                if chunk_calls:
                    collected_calls.extend(chunk_calls)
                if text:
                    yield StreamChunk(
                        provider=self.name,
                        model=model_name,
                        delta=text,
                        done=False,
                    )
        except Exception as exc:
            raise self._map_error(exc) from exc

        yield StreamChunk(
            provider=self.name,
            model=model_name,
            delta="",
            tool_calls=collected_calls,
            done=True,
            finish_reason=last_finish_reason,
        )
