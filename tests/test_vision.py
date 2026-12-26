"""Tests for the Ghost AI read-only Visual Intelligence Engine."""

import io
import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from PIL import Image, ImageDraw
from pymongo import AsyncMongoClient
from pymongo.errors import PyMongoError

from ghost_ai.agent import AgentEngine, TaskPlanner, ToolRegistry
from ghost_ai.automation import AutomationKillSwitch, AutomationPermissionGuard
from ghost_ai.config.settings import Settings
from ghost_ai.db import GhostRepositories, MongoDBManager
from ghost_ai.memory import MemoryStore
from ghost_ai.providers import (
    ChatMessage,
    GeminiProvider,
    GroqProvider,
    ImageAttachment,
    OllamaProvider,
    ProviderManager,
    ProviderResponse,
    ProviderVisionUnsupportedError,
    StreamChunk,
    ToolCall,
)
from ghost_ai.vision import (
    HybridElementDetector,
    MSSScreenCaptureService,
    RapidOCREngine,
    VisionAnalyzer,
    VisionCaptureError,
    VisionDisabledError,
    VisionOCRError,
    VisionPermissionError,
    register_vision_tools,
)


def _make_png_bytes(width: int = 320, height: int = 120, text: str | None = None) -> bytes:
    img = Image.new("RGB", (width, height), "white")
    if text:
        draw = ImageDraw.Draw(img)
        draw.text((20, 40), text, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeMSSGrab:
    def __init__(self, width: int, height: int, color_byte: int = 240) -> None:
        self.width = width
        self.height = height
        self.size = (width, height)
        self.rgb = bytes([color_byte]) * (width * height * 3)


class _FakeMSS:
    def __init__(self, *, fail_bitblt: bool = False, color_byte: int = 240) -> None:
        self.monitors = [
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
            {"left": 1920, "top": 0, "width": 1280, "height": 720},
        ]
        self._fail_bitblt = fail_bitblt
        self._color_byte = color_byte

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def grab(self, region: dict[str, int]) -> _FakeMSSGrab:
        if self._fail_bitblt:
            raise RuntimeError("Windows graphics function failed: BitBlt")
        return _FakeMSSGrab(int(region["width"]), int(region["height"]), color_byte=self._color_byte)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    shot_dir = tmp_path / "data" / "automation" / "screenshots"
    return Settings(
        _env_file=None,
        ghost_allowed_roots=str(tmp_path),
        ghost_data_dir=tmp_path / "data",
        ghost_sqlite_path=tmp_path / "data" / "state.json",
        ghost_log_dir=tmp_path / "logs",
        ghost_automation_dir=tmp_path / "data" / "automation",
        ghost_vision_screenshot_dir=shot_dir,
        **overrides,
    )


# ---------------------------------------------------------------------------
# 1 & 2. Screenshot capture, metadata, monitor/window selection, deduplication
# ---------------------------------------------------------------------------


async def test_screenshot_capture_monitor_window_and_deduplication(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    guard = AutomationPermissionGuard(settings)
    memory = MemoryStore(settings.ghost_sqlite_path)
    service = MSSScreenCaptureService(
        settings,
        guard,
        memory=memory,
        mss_factory=lambda: _FakeMSS(color_byte=210),
        foreground_window_fn=lambda: ("Notepad - Ghost", (100, 100, 640, 480)),
    )

    monitors = await service.get_monitors()
    assert len(monitors) == 2
    assert monitors[0].is_primary is True

    # Capture monitor 2
    shot1 = await service.capture(source="desktop", monitor_index=2)
    assert shot1.width == 1280 and shot1.height == 720
    assert shot1.monitor_index == 2
    assert shot1.deduplicated is False
    assert Path(shot1.file_path).exists()

    # Identical capture deduplicates without writing a second DB row
    shot_dup = await service.capture(source="desktop", monitor_index=2, deduplicate=True)
    assert shot_dup.screenshot_id == shot1.screenshot_id
    assert shot_dup.deduplicated is True
    assert len(await memory.list_screenshots()) == 1

    # Active window capture crops to foreground window bounds
    win_shot = await service.capture(source="desktop", active_window=True)
    assert win_shot.window_title == "Notepad - Ghost"
    assert win_shot.width == 640 and win_shot.height == 480

    loaded = await service.get_screenshot(win_shot.screenshot_id)
    assert loaded is not None and loaded.window_title == "Notepad - Ghost"


# ---------------------------------------------------------------------------
# 3. OCR extraction, bounding boxes, grouping, and secret redaction
# ---------------------------------------------------------------------------


async def test_ocr_extraction_bounding_boxes_and_secret_redaction(tmp_path: Path) -> None:
    img_path = tmp_path / "ocr_sample.png"
    img_path.write_bytes(_make_png_bytes(400, 160, "HELLO GHOST AI"))

    settings = _make_settings(tmp_path)

    # 1. Real RapidOCR run on synthetic PNG
    real_ocr = RapidOCREngine(settings)
    real_res = await real_ocr.extract_text(img_path)
    assert real_res.engine == "rapidocr"
    assert len(real_res.lines) >= 1
    assert "HELLO" in real_res.full_text.upper()
    assert real_res.lines[0].bbox.width > 0
    assert real_res.lines[0].confidence > 0.5

    # 2. Mocked OCR testing line grouping + secret redaction
    fake_boxes = [
        ([[10, 10], [120, 10], [120, 28], [10, 28]], "Welcome Ghost", 0.98),
        ([[10, 32], [200, 32], [200, 50], [10, 50]], "api_key=gsk_supersecret12345", 0.95),
        ([[10, 110], [180, 110], [180, 128], [10, 128]], "password=MySecretPass!", 0.92),
    ]
    mocked_ocr = RapidOCREngine(settings, ocr_callable=lambda _arr: (fake_boxes, [0.01]))
    res = await mocked_ocr.extract_text(img_path)
    assert len(res.lines) == 3
    assert len(res.blocks) == 2
    assert "gsk_supersecret12345" not in res.full_text
    assert "MySecretPass!" not in res.full_text
    assert "[REDACTED]" in res.full_text


# ---------------------------------------------------------------------------
# 4. Hybrid element detection (DOM / UIA priority over CV)
# ---------------------------------------------------------------------------


async def test_hybrid_element_detector_prefers_dom_and_uia_before_cv(tmp_path: Path) -> None:
    img_path = tmp_path / "ui.png"
    img_path.write_bytes(_make_png_bytes(300, 150))

    class _FakePage:
        def is_closed(self) -> bool:
            return False

        async def evaluate(self, _js: str, _max: int) -> list[dict[str, Any]]:
            return [
                {
                    "type": "button",
                    "label": "Sign in",
                    "enabled": True,
                    "bbox": {"x": 20, "y": 30, "width": 80, "height": 32},
                }
            ]

    fake_browser = SimpleNamespace(_pages=[_FakePage()], _active_index=0)
    fake_desktop = SimpleNamespace(
        get_window_info=lambda **_kw: [
            SimpleNamespace(
                title="Ghost Browser",
                class_name="Chrome_WidgetWin_1",
                is_enabled=True,
                rectangle={"left": 0, "top": 0, "right": 1280, "bottom": 720},
            )
        ],
        read_ui_elements=lambda _title, **_kw: [
            SimpleNamespace(
                name="Address bar",
                control_type="Edit",
                automation_id="url_bar",
                is_enabled=True,
                rectangle={"left": 50, "top": 10, "right": 450, "bottom": 40},
            )
        ],
    )

    detector = HybridElementDetector(browser=fake_browser, desktop=fake_desktop)  # type: ignore[arg-type]
    elements = await detector.detect(img_path)
    sources = {el.source for el in elements}
    assert "browser_dom" in sources
    assert "windows_uia" in sources
    # Because DOM & UIA succeeded, CV contour fallback should NOT needlessly run
    assert "visual_cv" not in sources

    # When neither DOM nor UIA exposes anything, CV contour fallback works on image regions
    cv_img = Image.new("RGB", (300, 150), "white")
    draw = ImageDraw.Draw(cv_img)
    draw.rectangle([30, 30, 160, 80], outline="black", width=3)
    cv_path = tmp_path / "cv_fallback.png"
    cv_img.save(cv_path)

    cv_only_detector = HybridElementDetector()
    cv_elements = await cv_only_detector.detect(cv_path, include_cv_fallback=True)
    assert any(el.source == "visual_cv" for el in cv_elements)


# ---------------------------------------------------------------------------
# 5, 6, 7, 8. VisionAnalyzer + Provider vision capabilities & privacy gating
# ---------------------------------------------------------------------------


def test_provider_vision_capability_detection_and_privacy_gating(tmp_path: Path) -> None:
    # Default: cloud screenshot upload disabled
    settings_local_default = _make_settings(
        tmp_path,
        groq_api_key="gsk_dummy",
        gemini_api_key="AIzaDummyKey123456",
        ghost_vision_allow_cloud=False,
    )
    providers = {
        "groq": GroqProvider(settings_local_default),
        "gemini": GeminiProvider(settings_local_default),
        "ollama": OllamaProvider(settings_local_default),
    }
    manager_default = ProviderManager(settings_local_default, providers)

    assert providers["groq"].supports_vision is False  # llama-3.3-70b-versatile is text-only
    assert providers["gemini"].supports_vision is True
    assert providers["ollama"].supports_vision is True  # qwen3.5:4b supports vision
    # Because GHOST_VISION_ALLOW_CLOUD=false, only ollama is eligible for images
    assert manager_default.ordered_candidates(require_vision=True) == ["ollama"]

    # When cloud upload IS authorized and Groq uses multimodal llama-4
    settings_cloud = _make_settings(
        tmp_path,
        groq_api_key="gsk_dummy",
        gemini_api_key="AIzaDummyKey123456",
        ghost_groq_model="meta-llama/llama-4-scout-17b-16e-instruct",
        ghost_vision_allow_cloud=True,
        ghost_local_only_mode=False,
    )
    cloud_providers = {
        "groq": GroqProvider(settings_cloud),
        "gemini": GeminiProvider(settings_cloud),
        "ollama": OllamaProvider(settings_cloud),
    }
    manager_cloud = ProviderManager(settings_cloud, cloud_providers)
    assert cloud_providers["groq"].supports_vision is True
    assert manager_cloud.ordered_candidates(require_vision=True) == ["groq", "gemini", "ollama"]

    # LOCAL_ONLY overrides GHOST_VISION_ALLOW_CLOUD
    settings_strict_local = _make_settings(
        tmp_path,
        groq_api_key="gsk_dummy",
        gemini_api_key="AIzaDummyKey123456",
        ghost_groq_model="meta-llama/llama-4-scout-17b-16e-instruct",
        ghost_vision_allow_cloud=True,
        ghost_local_only_mode=True,
    )
    manager_strict = ProviderManager(settings_strict_local, cloud_providers)
    assert manager_strict.ordered_candidates(require_vision=True) == ["ollama"]


async def test_vision_analyzer_local_vlm_and_cloud_privacy_block(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, ghost_vision_allow_cloud=False)
    guard = AutomationPermissionGuard(settings)
    memory = MemoryStore(settings.ghost_sqlite_path)
    capture = MSSScreenCaptureService(
        settings,
        guard,
        memory=memory,
        mss_factory=lambda: _FakeMSS(),
    )
    ocr = RapidOCREngine(
        settings,
        ocr_callable=lambda _arr: (
            [([[10, 10], [90, 10], [90, 30], [10, 30]], "Sign in", 0.99)],
            [0.01],
        ),
    )
    detector = HybridElementDetector()

    captured_images: list[Any] = []

    async def fake_ollama_chat(**kwargs: Any) -> Any:
        captured_images.append(kwargs["messages"][0].get("images"))
        return SimpleNamespace(
            model="qwen3.5:4b",
            done_reason="stop",
            message=SimpleNamespace(content="A sign-in dialog is visible.", tool_calls=None),
        )

    manager = ProviderManager(
        settings,
        {
            "gemini": GeminiProvider(settings),
            "ollama": OllamaProvider(settings, client=SimpleNamespace(chat=fake_ollama_chat)),
        },
    )
    analyzer = VisionAnalyzer(
        settings,
        guard,
        capture,
        ocr,
        detector,
        provider_manager=manager,
        memory=memory,
    )

    analysis = await analyzer.analyze(source="desktop", use_vlm=True, allow_cloud=False)
    assert analysis.vlm_provider == "ollama"
    assert analysis.vlm_model == "qwen3.5:4b"
    assert analysis.analysis_summary == "A sign-in dialog is visible."
    assert analysis.visible_text == ["Sign in"]
    assert len(captured_images[0]) == 1

    # Persisted in vision_analyses
    persisted = await memory.get_vision_analysis(analysis.analysis_id)
    assert persisted is not None and persisted.screenshot_id == analysis.screenshot_id

    # Requesting allow_cloud=True when GHOST_VISION_ALLOW_CLOUD=false raises VisionPermissionError
    with pytest.raises(VisionPermissionError):
        await analyzer.analyze(screenshot_id=analysis.screenshot_id, use_vlm=True, allow_cloud=True)


async def test_cloud_gemini_receives_image_bytes_only_when_authorized(tmp_path: Path) -> None:
    img_path = tmp_path / "cloud_ok.png"
    img_path.write_bytes(_make_png_bytes(100, 100))

    # Text-only Groq rejects direct image call with ProviderVisionUnsupportedError
    text_only_groq = GroqProvider(_make_settings(tmp_path, groq_api_key="gsk_key"))
    with pytest.raises(ProviderVisionUnsupportedError):
        await text_only_groq.generate(
            [ChatMessage(role="user", content="Describe", images=[ImageAttachment(file_path=str(img_path))])]
        )

    captured_contents: list[Any] = []

    async def fake_gem_generate(**kwargs: Any) -> Any:
        captured_contents.append(kwargs["contents"])
        return SimpleNamespace(
            model_version="gemini-4-hydrogen",
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(parts=[SimpleNamespace(text="Cloud vision OK", function_call=None)]),
                )
            ],
            usage_metadata=None,
        )

    settings_cloud = _make_settings(
        tmp_path,
        gemini_api_key="AIzaCloudAuthorized123",
        ghost_vision_allow_cloud=True,
        ghost_local_only_mode=False,
    )
    gemini = GeminiProvider(
        settings_cloud,
        client=SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=fake_gem_generate))
        ),
    )
    manager = ProviderManager(settings_cloud, {"gemini": gemini})
    resp = await manager.generate(
        [ChatMessage(role="user", content="Describe", images=[ImageAttachment(file_path=str(img_path))])]
    )
    assert resp.provider == "gemini"
    assert resp.content == "Cloud vision OK"
    assert len(captured_contents[0][0].parts) == 2


# ---------------------------------------------------------------------------
# 10 & 11. AgentEngine tool registration, kill switch & invalid screens
# ---------------------------------------------------------------------------


async def test_agent_engine_vision_tools_and_error_handling(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    kill_switch = AutomationKillSwitch()
    guard = AutomationPermissionGuard(settings, kill_switch=kill_switch)
    memory = MemoryStore(settings.ghost_sqlite_path)
    capture = MSSScreenCaptureService(settings, guard, memory=memory, mss_factory=lambda: _FakeMSS())
    ocr = RapidOCREngine(
        settings,
        ocr_callable=lambda _arr: (
            [([[5, 5], [85, 5], [85, 25], [5, 25]], "Dashboard", 0.96)],
            [0.01],
        ),
    )
    detector = HybridElementDetector()
    analyzer = VisionAnalyzer(settings, guard, capture, ocr, detector, memory=memory)

    registry = ToolRegistry()
    register_vision_tools(
        registry,
        permission_guard=guard,
        capture_service=capture,
        ocr_engine=ocr,
        detector=detector,
        analyzer=analyzer,
        memory=memory,
    )
    assert registry.list_names() == [
        "screen_analyze",
        "screen_capture",
        "screen_detect_elements",
        "screen_get_info",
        "screen_read_text",
        "screenshot_get",
    ]
    assert all(t.requires_confirmation is False for t in registry.list_tools())

    # Scripted AgentEngine calling screen_analyze
    class _ScriptedAgentProvider(OllamaProvider):
        def __init__(self) -> None:
            super().__init__(settings)
            self._turn = 0

        async def generate(self, messages: list[ChatMessage], tools: Any = None) -> ProviderResponse:
            self._turn += 1
            if self._turn == 1:
                return ProviderResponse(
                    provider="ollama",
                    model="qwen3.5:4b",
                    content="",
                    tool_calls=[
                        ToolCall(id="v1", name="screen_analyze", arguments={"source": "desktop"})
                    ],
                )
            return ProviderResponse(
                provider="ollama",
                model="qwen3.5:4b",
                content="The Dashboard screen is currently visible.",
            )

        async def stream(self, messages: list[ChatMessage], tools: Any = None) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(provider="ollama", model="qwen3.5:4b", delta="", done=True)

    engine = AgentEngine(
        ProviderManager(settings, {"ollama": _ScriptedAgentProvider()}),
        registry,
        planner=TaskPlanner(enable_llm_planning=False),
        memory=memory,
        settings=settings,
    )
    rec = await engine.run_task("Analyze my current screen")
    assert rec.status == "completed"
    assert rec.tool_calls[0].tool_name == "screen_analyze"
    assert rec.tool_calls[0].ok is True
    assert "Dashboard" in (rec.final_result or "")

    # Kill switch blocks vision tools cleanly
    kill_switch.activate("Privacy pause")
    blocked = await registry.execute("screen_capture", {"source": "desktop"})
    assert blocked.ok is False
    assert blocked.status == "denied"
    kill_switch.reset()

    # Invalid monitor index & inaccessible GDI desktop
    with pytest.raises(VisionCaptureError):
        await capture.capture(source="desktop", monitor_index=99)

    broken_capture = MSSScreenCaptureService(
        settings, guard, mss_factory=lambda: _FakeMSS(fail_bitblt=True)
    )
    with pytest.raises(VisionCaptureError) as bitblt_err:
        await broken_capture.capture(source="desktop")
    assert "interactive Windows desktop session" in str(bitblt_err.value)

    # Disabled vision & missing OCR image
    disabled_settings = _make_settings(tmp_path, ghost_vision_enabled=False)
    disabled_capture = MSSScreenCaptureService(
        disabled_settings, AutomationPermissionGuard(disabled_settings)
    )
    with pytest.raises(VisionDisabledError):
        await disabled_capture.capture()

    with pytest.raises(VisionOCRError):
        await ocr.extract_text(tmp_path / "does_not_exist.png")


# ---------------------------------------------------------------------------
# 9. Live MongoDB persistence test for screenshots + vision_analyses
# ---------------------------------------------------------------------------


async def _live_mongo_available(uri: str) -> bool:
    client = AsyncMongoClient(uri, serverSelectionTimeoutMS=1500)
    try:
        res = await client["ghost_ai_test"].command("ping")
        return bool(res and res.get("ok") == 1)
    except (PyMongoError, OSError):
        return False
    finally:
        await client.aclose()


async def _clear_vision_test_collections(manager: MongoDBManager) -> None:
    if manager._client is None:
        return
    db = manager._client["ghost_ai_test"]
    for coll_name in ("screenshots", "vision_analyses"):
        await db[coll_name].delete_many({})


async def test_vision_mongodb_persistence_live(tmp_path: Path) -> None:
    uri = os.environ.get("GHOST_TEST_MONGODB_URI", "").strip()
    if not uri:
        pytest.skip("GHOST_TEST_MONGODB_URI is not set")
    if not await _live_mongo_available(uri):
        pytest.skip("MongoDB test server is not reachable via GHOST_TEST_MONGODB_URI")

    db_name = "ghost_ai_test"
    settings = _make_settings(tmp_path, mongodb_uri=uri, mongodb_database=db_name)
    manager = MongoDBManager(settings)
    repos = GhostRepositories(manager)
    memory = MemoryStore(repositories=repos)

    try:
        await memory.initialize()
        await _clear_vision_test_collections(manager)
        guard = AutomationPermissionGuard(settings)
        capture = MSSScreenCaptureService(
            settings,
            guard,
            memory=memory,
            mss_factory=lambda: _FakeMSS(color_byte=180),
        )
        ocr = RapidOCREngine(
            settings,
            ocr_callable=lambda _arr: (
                [([[10, 10], [100, 10], [100, 30], [10, 30]], "Settings", 0.97)],
                [0.01],
            ),
        )
        analyzer = VisionAnalyzer(
            settings, guard, capture, ocr, HybridElementDetector(), memory=memory
        )

        analysis = await analyzer.analyze(source="desktop", use_vlm=False)
        stored_shot = await repos.screenshots.get_by_id(analysis.screenshot_id)
        stored_analysis = await repos.vision_analyses.get_by_id(analysis.analysis_id)
        assert stored_shot is not None
        assert stored_analysis is not None
        assert stored_analysis.visible_text == ["Settings"]
    finally:
        try:
            await _clear_vision_test_collections(manager)
        except PyMongoError:
            pass
        await memory.close()
