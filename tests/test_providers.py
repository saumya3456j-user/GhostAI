"""Automated tests for Groq, Gemini, Ollama adapters and ProviderManager failover."""

import asyncio
from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest
from google.genai import errors as genai_errors

from ghost_ai.config.settings import Settings
from ghost_ai.providers import (
    AllProvidersFailedError,
    ChatMessage,
    GeminiProvider,
    GroqProvider,
    OllamaProvider,
    ProviderManager,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ToolDefinition,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _async_iter(items: list[Any]):
    for item in items:
        yield item


def _sample_tools() -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="get_time",
            description="Return the current local time.",
            parameters={"type": "object", "properties": {"tz": {"type": "string"}}},
        )
    ]


# ---------------------------------------------------------------------------
# 1. Groq connection (generate, stream, tool calls)
# ---------------------------------------------------------------------------


async def test_groq_generate_and_tool_call() -> None:
    captured_kwargs: dict[str, Any] = {}

    async def fake_create(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_1",
                                function=SimpleNamespace(
                                    name="get_time",
                                    arguments='{"tz": "Asia/Kolkata"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8, total_tokens=20),
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
        models=SimpleNamespace(list=lambda: None),
    )
    settings = Settings(_env_file=None, groq_api_key="gsk_test_1234567890")
    provider = GroqProvider(settings, client=fake_client)

    response = await provider.generate(
        [ChatMessage(role="user", content="What time is it?")],
        tools=_sample_tools(),
    )

    assert provider.supports_vision is False
    assert response.provider == "groq"
    assert response.model == "openai/gpt-oss-120b"
    assert response.finish_reason == "tool_calls"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].name == "get_time"
    assert response.tool_calls[0].arguments == {"tz": "Asia/Kolkata"}
    assert response.usage == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    assert captured_kwargs["model"] == "openai/gpt-oss-120b"
    assert captured_kwargs["max_completion_tokens"] == 4096
    assert captured_kwargs["reasoning_effort"] == "low"
    assert captured_kwargs["tools"][0]["function"]["name"] == "get_time"


async def test_groq_stream_text_and_tool_calls() -> None:
    chunks = [
        SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(content="Hello ", tool_calls=None),
                )
            ],
        ),
        SimpleNamespace(
            model="openai/gpt-oss-120b",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    delta=SimpleNamespace(content="Ghost", tool_calls=None),
                )
            ],
        ),
    ]

    async def fake_create(**kwargs: Any) -> Any:
        assert kwargs["stream"] is True
        return _async_iter(chunks)

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
    )
    settings = Settings(_env_file=None, groq_api_key="gsk_test_stream")
    provider = GroqProvider(settings, client=fake_client)

    emitted = [
        chunk
        async for chunk in provider.stream([ChatMessage(role="user", content="Hi")])
    ]

    assert [c.delta for c in emitted if not c.done] == ["Hello ", "Ghost"]
    assert emitted[-1].done is True
    assert emitted[-1].provider == "groq"
    assert emitted[-1].finish_reason == "stop"


# ---------------------------------------------------------------------------
# 2. Gemini connection (generate, stream, tool calling)
# ---------------------------------------------------------------------------


async def test_gemini_generate_stream_and_tool_call() -> None:
    captured_calls: list[dict[str, Any]] = []

    async def fake_generate_content(**kwargs: Any) -> Any:
        captured_calls.append(kwargs)
        return SimpleNamespace(
            model_version="gemini-4-hydrogen",
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(text="Checking time.", function_call=None),
                            SimpleNamespace(
                                text=None,
                                function_call=SimpleNamespace(
                                    id="gem-1",
                                    name="get_time",
                                    args={"tz": "UTC"},
                                ),
                            ),
                        ]
                    ),
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        )

    async def fake_generate_content_stream(**kwargs: Any) -> Any:
        return _async_iter(
            [
                SimpleNamespace(
                    model_version="gemini-4-hydrogen",
                    candidates=[
                        SimpleNamespace(
                            finish_reason=None,
                            content=SimpleNamespace(
                                parts=[SimpleNamespace(text="Hi ", function_call=None)]
                            ),
                        )
                    ],
                ),
                SimpleNamespace(
                    model_version="gemini-4-hydrogen",
                    candidates=[
                        SimpleNamespace(
                            finish_reason="STOP",
                            content=SimpleNamespace(
                                parts=[SimpleNamespace(text="there", function_call=None)]
                            ),
                        )
                    ],
                ),
            ]
        )

    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(
                generate_content=fake_generate_content,
                generate_content_stream=fake_generate_content_stream,
            )
        )
    )
    settings = Settings(_env_file=None, gemini_api_key="AIzaFakeGeminiKey12345")
    provider = GeminiProvider(settings, client=fake_client)

    res = await provider.generate(
        [
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Time?"),
        ],
        tools=_sample_tools(),
    )
    assert res.provider == "gemini"
    assert res.content == "Checking time."
    assert res.tool_calls[0].name == "get_time"
    assert res.tool_calls[0].arguments == {"tz": "UTC"}
    assert captured_calls[0]["config"].system_instruction == "Be concise."

    streamed = [
        c async for c in provider.stream([ChatMessage(role="user", content="Hi")])
    ]
    assert "".join(c.delta for c in streamed) == "Hi there"
    assert streamed[-1].done is True
    assert streamed[-1].provider == "gemini"


# ---------------------------------------------------------------------------
# 3. Ollama connection (generate, stream, think=false for tools)
# ---------------------------------------------------------------------------


async def test_ollama_generate_and_stream_respects_config_and_think_false() -> None:
    captured: list[dict[str, Any]] = []

    async def fake_chat(**kwargs: Any) -> Any:
        captured.append(kwargs)
        if kwargs.get("stream"):
            return _async_iter(
                [
                    SimpleNamespace(
                        model="qwen3.5:4b",
                        done=False,
                        done_reason=None,
                        message=SimpleNamespace(content="Local ", tool_calls=None),
                    ),
                    SimpleNamespace(
                        model="qwen3.5:4b",
                        done=True,
                        done_reason="stop",
                        message=SimpleNamespace(content="OK", tool_calls=None),
                    ),
                ]
            )
        return SimpleNamespace(
            model="qwen3.5:4b",
            done_reason="stop",
            prompt_eval_count=14,
            eval_count=6,
            message=SimpleNamespace(
                content="",
                tool_calls=[
                    SimpleNamespace(
                        function=SimpleNamespace(name="get_time", arguments={"tz": "IST"})
                    )
                ],
            ),
        )

    fake_client = SimpleNamespace(chat=fake_chat)
    settings = Settings(
        _env_file=None,
        ghost_ollama_model="qwen3.5:4b",
        ghost_ollama_num_ctx=4096,
        ghost_ollama_keep_alive="5m",
        ghost_ollama_think=True,  # Even when True, tool calls must force think=False.
    )
    provider = OllamaProvider(settings, client=fake_client)

    res = await provider.generate(
        [ChatMessage(role="user", content="Time in IST?")],
        tools=_sample_tools(),
    )
    assert res.provider == "ollama"
    assert res.model == "qwen3.5:4b"
    assert res.tool_calls[0].name == "get_time"
    assert res.tool_calls[0].arguments == {"tz": "IST"}
    assert captured[0]["think"] is False
    assert captured[0]["options"] == {"num_ctx": 4096}
    assert captured[0]["keep_alive"] == "5m"

    streamed = [
        c async for c in provider.stream([ChatMessage(role="user", content="Ping")])
    ]
    assert "".join(c.delta for c in streamed) == "Local OK"
    assert streamed[-1].done is True
    assert streamed[-1].provider == "ollama"


# ---------------------------------------------------------------------------
# 4. Provider health checks
# ---------------------------------------------------------------------------


async def test_provider_health_checks_and_manager_status() -> None:
    async def ok_groq_list() -> Any:
        return SimpleNamespace(data=[])

    async def fail_gemini_get(*, model: str) -> Any:
        raise httpx.ConnectError("offline")

    async def ok_ollama_list() -> Any:
        return SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:4b")])

    settings = Settings(
        _env_file=None,
        groq_api_key="gsk_health_key",
        gemini_api_key="AIzaHealthKey123456",
    )
    providers = {
        "groq": GroqProvider(
            settings,
            client=SimpleNamespace(models=SimpleNamespace(list=ok_groq_list)),
        ),
        "gemini": GeminiProvider(
            settings,
            client=SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(get=fail_gemini_get))),
        ),
        "ollama": OllamaProvider(
            settings,
            client=SimpleNamespace(list=ok_ollama_list),
        ),
    }
    manager = ProviderManager(settings, providers)
    statuses = await manager.check_health()

    assert statuses["groq"].available is True
    assert statuses["gemini"].available is False
    assert statuses["ollama"].available is True

    # Ollama health_check returns False if configured model is not downloaded.
    missing_model_ollama = OllamaProvider(
        settings,
        client=SimpleNamespace(
            list=lambda: asyncio.sleep(
                0, result=SimpleNamespace(models=[SimpleNamespace(model="other:7b")])
            )
        ),
    )
    assert await missing_model_ollama.health_check() is False


# ---------------------------------------------------------------------------
# 5 & 6. Automatic fallback: Groq -> Gemini -> Ollama
# ---------------------------------------------------------------------------


async def test_fallback_groq_to_gemini_and_circuit_breaker() -> None:
    clock = _FakeClock()
    groq_calls = 0
    gemini_calls = 0

    class FailingGroq(GroqProvider):
        async def generate(self, messages: list[ChatMessage], tools: Any = None) -> Any:
            nonlocal groq_calls
            groq_calls += 1
            raise ProviderRateLimitError("groq", "429 Too Many Requests")

    class WorkingGemini(GeminiProvider):
        async def generate(self, messages: list[ChatMessage], tools: Any = None) -> Any:
            nonlocal gemini_calls
            gemini_calls += 1
            return await super().generate(messages, tools)

    async def fake_gem_generate(**kwargs: Any) -> Any:
        return SimpleNamespace(
            model_version="gemini-4-hydrogen",
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="Handled by Gemini", function_call=None)]
                    ),
                )
            ],
            usage_metadata=None,
        )

    settings = Settings(
        _env_file=None,
        groq_api_key="gsk_test",
        gemini_api_key="AIzaTestKey12345",
        ghost_circuit_cooldown_seconds=60.0,
    )
    providers = {
        "groq": FailingGroq(settings),
        "gemini": WorkingGemini(
            settings,
            client=SimpleNamespace(
                aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_gem_generate))
            ),
        ),
        "ollama": OllamaProvider(settings),
    }
    manager = ProviderManager(settings, providers, clock=clock)

    res1 = await manager.generate([ChatMessage(role="user", content="Hello")])
    assert res1.provider == "gemini"
    assert res1.content == "Handled by Gemini"
    assert manager.last_provider_used == "gemini"
    assert groq_calls == 1
    assert manager.circuits["groq"].is_open(clock()) is True

    # Second call within cooldown must skip Groq without calling it again.
    res2 = await manager.generate([ChatMessage(role="user", content="Hello again")])
    assert res2.provider == "gemini"
    assert groq_calls == 1
    assert gemini_calls == 2


async def test_fallback_gemini_to_ollama_including_stream() -> None:
    async def failing_groq_create(**kwargs: Any) -> Any:
        raise httpx.ConnectError("groq unreachable")

    async def failing_gem_generate(**kwargs: Any) -> Any:
        raise genai_errors.APIError(503, {"error": {"message": "Service unavailable"}})

    async def failing_gem_stream(**kwargs: Any) -> Any:
        raise genai_errors.APIError(503, {"error": {"message": "Stream unavailable"}})

    async def ok_ollama_chat(**kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return _async_iter(
                [
                    SimpleNamespace(
                        model="qwen3.5:4b",
                        done=True,
                        done_reason="stop",
                        message=SimpleNamespace(content="Ollama stream fallback", tool_calls=None),
                    )
                ]
            )
        return SimpleNamespace(
            model="qwen3.5:4b",
            done_reason="stop",
            message=SimpleNamespace(content="Ollama fallback", tool_calls=None),
        )

    settings = Settings(
        _env_file=None,
        groq_api_key="gsk_test",
        gemini_api_key="AIzaTestKey12345",
    )
    providers = {
        "groq": GroqProvider(
            settings,
            client=SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=failing_groq_create))
            ),
        ),
        "gemini": GeminiProvider(
            settings,
            client=SimpleNamespace(
                aio=SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=failing_gem_generate,
                        generate_content_stream=failing_gem_stream,
                    )
                )
            ),
        ),
        "ollama": OllamaProvider(settings, client=SimpleNamespace(chat=ok_ollama_chat)),
    }
    manager = ProviderManager(settings, providers)

    res = await manager.generate([ChatMessage(role="user", content="Offline test")])
    assert res.provider == "ollama"
    assert res.content == "Ollama fallback"

    # Reset circuits and verify stream fallback from Gemini to Ollama before first chunk.
    manager.reset_circuit()
    streamed = [c async for c in manager.stream([ChatMessage(role="user", content="Stream")])]
    assert streamed[-1].provider == "ollama"
    assert streamed[-1].delta == "Ollama stream fallback"


# ---------------------------------------------------------------------------
# 7. Local-only privacy mode
# ---------------------------------------------------------------------------


async def test_local_only_mode_routes_exclusively_to_ollama() -> None:
    groq_called = False
    gemini_called = False

    class SpyGroq(GroqProvider):
        async def generate(self, messages: list[ChatMessage], tools: Any = None) -> Any:
            nonlocal groq_called
            groq_called = True
            raise AssertionError("Groq should not be called in local-only mode")

    class SpyGemini(GeminiProvider):
        async def generate(self, messages: list[ChatMessage], tools: Any = None) -> Any:
            nonlocal gemini_called
            gemini_called = True
            raise AssertionError("Gemini should not be called in local-only mode")

    async def ok_ollama_chat(**kwargs: Any) -> Any:
        return SimpleNamespace(
            model="qwen3.5:4b",
            done_reason="stop",
            message=SimpleNamespace(content="Private local reply", tool_calls=None),
        )

    settings = Settings(
        _env_file=None,
        ghost_local_only_mode=True,
        groq_api_key="gsk_valid_key",
        gemini_api_key="AIzaValidKey12345",
    )
    providers = {
        "groq": SpyGroq(settings),
        "gemini": SpyGemini(settings),
        "ollama": OllamaProvider(settings, client=SimpleNamespace(chat=ok_ollama_chat)),
    }
    manager = ProviderManager(settings, providers)

    assert manager.ordered_candidates() == ["ollama"]
    res = await manager.generate([ChatMessage(role="user", content="Keep this local")])
    assert res.provider == "ollama"
    assert res.content == "Private local reply"
    assert groq_called is False
    assert gemini_called is False


# ---------------------------------------------------------------------------
# 8. Invalid API key handling (no endless retries + secret redaction)
# ---------------------------------------------------------------------------


async def test_invalid_api_key_stops_retrying_and_never_leaks_secret() -> None:
    clock = _FakeClock()
    secret_key = "gsk_super_secret_invalid_key_999"
    groq_attempts = 0

    async def bad_auth_create(**kwargs: Any) -> Any:
        nonlocal groq_attempts
        groq_attempts += 1
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(401, request=req)
        raise groq.AuthenticationError(
            f"Invalid API key provided: {secret_key}",
            response=resp,
            body=None,
        )

    async def bad_gemini_generate(**kwargs: Any) -> Any:
        raise genai_errors.APIError(400, {"error": {"message": "API_KEY_INVALID"}})

    async def ok_ollama_chat(**kwargs: Any) -> Any:
        return SimpleNamespace(
            model="qwen3.5:4b",
            done_reason="stop",
            message=SimpleNamespace(content="Fallback after bad keys", tool_calls=None),
        )

    settings = Settings(
        _env_file=None,
        groq_api_key=secret_key,
        gemini_api_key="AIzaInvalidKey123456",
        ghost_circuit_cooldown_seconds=10.0,
    )
    providers = {
        "groq": GroqProvider(
            settings,
            client=SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=bad_auth_create))
            ),
        ),
        "gemini": GeminiProvider(
            settings,
            client=SimpleNamespace(
                aio=SimpleNamespace(models=SimpleNamespace(generate_content=bad_gemini_generate))
            ),
        ),
        "ollama": OllamaProvider(settings, client=SimpleNamespace(chat=ok_ollama_chat)),
    }
    manager = ProviderManager(settings, providers, clock=clock)

    res = await manager.generate([ChatMessage(role="user", content="Hi")])
    assert res.provider == "ollama"
    assert groq_attempts == 1
    assert manager.circuits["groq"].auth_failed is True
    assert manager.circuits["gemini"].auth_failed is True
    assert secret_key not in (manager.circuits["groq"].last_error or "")
    assert "[REDACTED]" in (manager.circuits["groq"].last_error or "")

    # Even after cooldown time passes, auth_failed keeps invalid keys disabled.
    clock.advance(1000.0)
    assert manager.ordered_candidates() == ["ollama"]
    await manager.generate([ChatMessage(role="user", content="Second try")])
    assert groq_attempts == 1


# ---------------------------------------------------------------------------
# 9. Timeout handling and cooldown recovery
# ---------------------------------------------------------------------------


async def test_timeout_handling_trips_circuit_and_recovers_after_cooldown() -> None:
    clock = _FakeClock()

    async def slow_groq_create(**kwargs: Any) -> Any:
        await asyncio.sleep(1.0)
        return None

    async def slow_gemini_generate(**kwargs: Any) -> Any:
        raise httpx.ReadTimeout("Gemini read timeout")

    async def slow_ollama_chat(**kwargs: Any) -> Any:
        raise TimeoutError("Ollama timed out")

    settings = Settings(
        _env_file=None,
        groq_api_key="gsk_timeout_key",
        gemini_api_key="AIzaTimeoutKey12345",
        ghost_request_timeout_seconds=0.05,
        ghost_circuit_cooldown_seconds=30.0,
    )
    groq_provider = GroqProvider(
        settings,
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=slow_groq_create))
        ),
    )

    with pytest.raises(ProviderTimeoutError):
        await groq_provider.generate([ChatMessage(role="user", content="Slow")])

    providers = {
        "groq": groq_provider,
        "gemini": GeminiProvider(
            settings,
            client=SimpleNamespace(
                aio=SimpleNamespace(models=SimpleNamespace(generate_content=slow_gemini_generate))
            ),
        ),
        "ollama": OllamaProvider(settings, client=SimpleNamespace(chat=slow_ollama_chat)),
    }
    manager = ProviderManager(settings, providers, clock=clock)

    with pytest.raises(AllProvidersFailedError) as exc_info:
        await manager.generate([ChatMessage(role="user", content="Everyone times out")])

    assert set(exc_info.value.errors.keys()) == {"groq", "gemini", "ollama"}
    assert all(isinstance(err, ProviderTimeoutError) for err in exc_info.value.errors.values())
    assert manager.ordered_candidates() == []

    # After cooldown expires, candidates become eligible again.
    clock.advance(31.0)
    assert manager.ordered_candidates() == ["groq", "gemini", "ollama"]


# ---------------------------------------------------------------------------
# 10. Conversation continuity during provider switching
# ---------------------------------------------------------------------------


async def test_conversation_continuity_across_provider_switches() -> None:
    seen_by_gemini: list[Any] = []
    seen_by_ollama: list[Any] = []

    async def groq_ok_turn1(**kwargs: Any) -> Any:
        return SimpleNamespace(
            model="llama-3.3-70b-versatile",
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="call_abc",
                                function=SimpleNamespace(
                                    name="get_time",
                                    arguments='{"tz": "UTC"}',
                                ),
                            )
                        ],
                    ),
                )
            ],
            usage=None,
        )

    async def groq_fail_turn2(**kwargs: Any) -> Any:
        raise httpx.ConnectError("Groq disconnected mid-conversation")

    async def gemini_turn2(**kwargs: Any) -> Any:
        seen_by_gemini.append(kwargs)
        return SimpleNamespace(
            model_version="gemini-4-hydrogen",
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="It is 18:00 UTC.", function_call=None)]
                    ),
                )
            ],
            usage_metadata=None,
        )

    async def gemini_fail_turn3(**kwargs: Any) -> Any:
        raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})

    async def ollama_turn3(**kwargs: Any) -> Any:
        seen_by_ollama.append(kwargs)
        return SimpleNamespace(
            model="qwen3.5:4b",
            done_reason="stop",
            message=SimpleNamespace(content="Summary: 18:00 UTC.", tool_calls=None),
        )

    settings = Settings(
        _env_file=None,
        groq_api_key="gsk_cont_key",
        gemini_api_key="AIzaContKey123456",
        ghost_circuit_cooldown_seconds=60.0,
    )

    groq_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=groq_ok_turn1))
    )
    gemini_client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=gemini_turn2))
    )
    ollama_client = SimpleNamespace(chat=ollama_turn3)

    manager = ProviderManager(
        settings,
        {
            "groq": GroqProvider(settings, client=groq_client),
            "gemini": GeminiProvider(settings, client=gemini_client),
            "ollama": OllamaProvider(settings, client=ollama_client),
        },
    )

    history = [
        ChatMessage(role="system", content="You are Ghost AI."),
        ChatMessage(role="user", content="What time is it in UTC?"),
    ]

    # Turn 1: Groq handles and emits a tool call.
    turn1 = await manager.generate(history, tools=_sample_tools())
    assert turn1.provider == "groq"
    history.append(ChatMessage(role="assistant", content=turn1.content, tool_calls=turn1.tool_calls))
    history.append(
        ChatMessage(
            role="tool",
            name="get_time",
            tool_call_id=turn1.tool_calls[0].id,
            content='{"time": "18:00 UTC"}',
        )
    )

    # Turn 2: Groq drops; Gemini seamlessly receives full history including tool call & result.
    groq_client.chat.completions.create = groq_fail_turn2
    turn2 = await manager.generate(history, tools=_sample_tools())
    assert turn2.provider == "gemini"
    assert turn2.content == "It is 18:00 UTC."
    assert len(seen_by_gemini[0]["contents"]) == 3  # user, model(tool_call), user(tool_result)

    history.append(ChatMessage(role="assistant", content=turn2.content))
    history.append(ChatMessage(role="user", content="Summarize that in one line."))

    # Turn 3: Gemini hits quota; Ollama receives all prior turns intact.
    gemini_client.aio.models.generate_content = gemini_fail_turn3
    turn3 = await manager.generate(history)
    assert turn3.provider == "ollama"
    assert turn3.content == "Summary: 18:00 UTC."
    ollama_roles = [m["role"] for m in seen_by_ollama[0]["messages"]]
    assert ollama_roles == ["system", "user", "assistant", "tool", "assistant", "user"]
