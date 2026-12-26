"""Unit and live integration tests for MongoDB layer, repositories, and SQLite migration."""

import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pymongo import AsyncMongoClient
from pymongo.errors import ConnectionFailure, DuplicateKeyError, PyMongoError

from ghost_ai.agent import AgentEngine, TaskPlanner, create_default_tool_registry
from ghost_ai.api.app import create_app
from ghost_ai.automation import (
    AutomationExecutor,
    AutomationPermissionGuard,
    PlaywrightBrowserAdapter,
    WindowsDesktopAdapter,
    register_automation_tools,
)
from ghost_ai.config.settings import Settings
from ghost_ai.db import (
    AuditLogDocument,
    AutomationLogDocument,
    DatabaseConnectionError,
    DuplicateRecordError,
    GhostRepositories,
    MemoryDocument,
    MongoDBManager,
    ScreenshotDocument,
    TaskDocument,
    mask_mongodb_uri,
)
from ghost_ai.db.migration import migrate_sqlite_to_mongodb
from ghost_ai.memory import MemoryStore
from ghost_ai.providers import (
    BaseProvider,
    ChatMessage,
    ProviderManager,
    ProviderResponse,
    ToolCall,
)

# ---------------------------------------------------------------------------
# In-memory AsyncMongoClient mock for fast unit tests
# ---------------------------------------------------------------------------


class _FakeInsertResult:
    def __init__(self, inserted_id: Any) -> None:
        self.inserted_id = inserted_id


class _FakeUpdateResult:
    def __init__(self, upserted_id: Any = None) -> None:
        self.upserted_id = upserted_id


class _FakeDeleteResult:
    def __init__(self, deleted_count: int) -> None:
        self.deleted_count = deleted_count


class _FakeCursor:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._docs = list(docs)

    def sort(self, field: str, direction: int) -> "_FakeCursor":
        self._docs.sort(key=lambda d: d.get(field) or "", reverse=(direction < 0))
        return self

    def limit(self, count: int) -> "_FakeCursor":
        self._docs = self._docs[:count]
        return self

    async def to_list(self, length: int | None = None) -> list[dict[str, Any]]:
        if length is None:
            return list(self._docs)
        return list(self._docs[:length])


class _FakeCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.unique_fields: set[str] = set()
        self.indexes: list[Any] = []

    async def create_indexes(self, indexes: list[Any]) -> list[str]:
        self.indexes.extend(indexes)
        for idx in indexes:
            doc = idx.document
            if doc.get("unique"):
                for field_name in doc["key"]:
                    self.unique_fields.add(field_name)
        return [idx.document.get("name", "idx") for idx in indexes]

    def _matches(self, doc: dict[str, Any], query: dict[str, Any]) -> bool:
        for k, v in query.items():
            if doc.get(k) != v:
                return False
        return True

    def _check_unique(self, payload: dict[str, Any], *, exclude_idx: int | None = None) -> None:
        for field in self.unique_fields:
            val = payload.get(field)
            for idx, existing in enumerate(self.docs):
                if idx == exclude_idx:
                    continue
                if existing.get(field) == val:
                    raise DuplicateKeyError(f"E11000 duplicate key error on {field}={val}")

    async def insert_one(self, payload: dict[str, Any]) -> _FakeInsertResult:
        self._check_unique(payload)
        stored = dict(payload)
        stored.setdefault("_id", uuid.uuid4().hex)
        self.docs.append(stored)
        return _FakeInsertResult(stored["_id"])

    async def update_one(
        self,
        query: dict[str, Any],
        update: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> _FakeUpdateResult:
        for doc in self.docs:
            if self._matches(doc, query):
                return _FakeUpdateResult(upserted_id=None)
        if upsert and "$setOnInsert" in update:
            payload = dict(update["$setOnInsert"])
            self._check_unique(payload)
            payload.setdefault("_id", uuid.uuid4().hex)
            self.docs.append(payload)
            return _FakeUpdateResult(upserted_id=payload["_id"])
        return _FakeUpdateResult(upserted_id=None)

    async def replace_one(
        self,
        query: dict[str, Any],
        replacement: dict[str, Any],
        *,
        upsert: bool = False,
    ) -> _FakeUpdateResult:
        for idx, doc in enumerate(self.docs):
            if self._matches(doc, query):
                self._check_unique(replacement, exclude_idx=idx)
                updated = dict(replacement)
                updated["_id"] = doc.get("_id", uuid.uuid4().hex)
                self.docs[idx] = updated
                return _FakeUpdateResult(upserted_id=None)
        if upsert:
            res = await self.insert_one(replacement)
            return _FakeUpdateResult(upserted_id=res.inserted_id)
        return _FakeUpdateResult(upserted_id=None)

    async def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        for doc in self.docs:
            if self._matches(doc, query):
                return dict(doc)
        return None

    def find(self, query: dict[str, Any]) -> _FakeCursor:
        matched = [dict(doc) for doc in self.docs if self._matches(doc, query)]
        return _FakeCursor(matched)

    async def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for doc in self.docs if self._matches(doc, query))

    async def delete_one(self, query: dict[str, Any]) -> _FakeDeleteResult:
        for idx, doc in enumerate(self.docs):
            if self._matches(doc, query):
                self.docs.pop(idx)
                return _FakeDeleteResult(1)
        return _FakeDeleteResult(0)


class _FakeDatabase:
    def __init__(self) -> None:
        self._collections: dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        if name not in self._collections:
            self._collections[name] = _FakeCollection()
        return self._collections[name]


class _FakeAdmin:
    def __init__(self, fail_ping: bool = False) -> None:
        self.fail_ping = fail_ping

    async def command(self, name: str) -> dict[str, Any]:
        if name == "ping" and self.fail_ping:
            raise ConnectionFailure("MongoDB unreachable")
        return {"ok": 1.0}


class _FakeAsyncMongoClient:
    def __init__(self, *, fail_ping: bool = False) -> None:
        self.admin = _FakeAdmin(fail_ping=fail_ping)
        self._dbs: dict[str, _FakeDatabase] = {}
        self.closed = False

    def __getitem__(self, db_name: str) -> _FakeDatabase:
        if db_name not in self._dbs:
            self._dbs[db_name] = _FakeDatabase()
        return self._dbs[db_name]

    async def aclose(self) -> None:
        self.closed = True


class _DummyProvider(BaseProvider):
    name = "ollama"

    async def health_check(self) -> bool:
        return True

    async def generate(self, messages: list[ChatMessage], tools: Any = None) -> ProviderResponse:
        return ProviderResponse(provider="ollama", model="qwen3.5:4b", content="Mongo OK")

    async def stream(self, messages: list[ChatMessage], tools: Any = None):
        raise NotImplementedError


def _create_sample_sqlite_db(db_path: Path, *, include_corrupt_row: bool = False) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE tasks (
            task_id TEXT PRIMARY KEY,
            user_request TEXT NOT NULL,
            status TEXT NOT NULL,
            planned_steps_json TEXT NOT NULL,
            tool_calls_json TEXT NOT NULL,
            messages_json TEXT NOT NULL,
            provider_used TEXT,
            model_used TEXT,
            progress_message TEXT NOT NULL,
            final_result TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL,
            status TEXT NOT NULL,
            output_summary TEXT NOT NULL,
            duration_ms INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    now_iso = "2026-12-01T10:00:00+00:00"
    conn.execute(
        """
        INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            "task-001",
            "Check time",
            "completed",
            '[{"step_id": 1, "description": "Get time", "status": "completed"}]',
            '[{"tool_name": "get_current_time", "arguments": {"timezone_name": "UTC"}, "ok": true}]',
            '[{"role": "user", "content": "Check time"}, {"role": "assistant", "content": "10:00 UTC"}]',
            "ollama",
            "qwen3.5:4b",
            "Completed",
            "10:00 UTC",
            None,
            now_iso,
            now_iso,
            now_iso,
        ),
    )
    if include_corrupt_row:
        conn.execute(
            """
            INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                "task-bad",
                "Broken row",
                "failed",
                "NOT-VALID-JSON",
                "[]",
                "[]",
                None,
                None,
                "Broken",
                None,
                None,
                now_iso,
                now_iso,
                None,
            ),
        )
    conn.execute(
        """
        INSERT INTO audit_logs (task_id, tool_name, arguments_json, status, output_summary, duration_ms, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """,
        (
            "task-001",
            "get_current_time",
            '{"timezone_name": "UTC", "api_key": "gsk_secret_123456"}',
            "success",
            '{"time": "10:00:00"}',
            12,
            now_iso,
        ),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Unit tests (mocked AsyncMongoClient)
# ---------------------------------------------------------------------------


async def test_mongodb_manager_connection_error_and_uri_masking() -> None:
    masked = mask_mongodb_uri("mongodb://admin:supersecret@localhost:27017/ghost_ai")
    assert "supersecret" not in masked
    assert "[REDACTED]:[REDACTED]@" in masked

    settings = Settings(_env_file=None, mongodb_uri="mongodb://localhost:27017")
    failing_client = _FakeAsyncMongoClient(fail_ping=True)
    manager = MongoDBManager(settings, client=failing_client)

    assert await manager.ping() is False
    with pytest.raises(DatabaseConnectionError):
        await manager.connect()


async def test_repositories_crud_duplicates_and_secret_redaction() -> None:
    settings = Settings(_env_file=None, mongodb_database="ghost_ai_unit")
    fake_client = _FakeAsyncMongoClient()
    manager = MongoDBManager(settings, client=fake_client)
    repos = GhostRepositories(manager)
    await repos.initialize()

    # 1. Tasks + duplicate prevention
    task = TaskDocument(task_id="t-100", user_request="Hello Ghost")
    await repos.tasks.insert_one(task)
    loaded = await repos.tasks.get_by_id("t-100")
    assert loaded is not None and loaded.user_request == "Hello Ghost"
    with pytest.raises(DuplicateRecordError):
        await repos.tasks.insert_one(task)

    # 2. Conversations
    conv = await repos.conversations.upsert_for_task(
        conversation_id="conv-t-100",
        messages=[ChatMessage(role="user", content="Hi")],
        task_id="t-100",
    )
    assert conv.task_ids == ["t-100"]

    # 3. Memories
    mem = MemoryDocument(memory_id="m-1", content="Prefers dark mode", metadata={"source": "user"})
    await repos.memories.insert_one(mem)
    assert len(await repos.memories.list_recent()) == 1

    # 4. Audit logs (secrets redacted)
    audit = AuditLogDocument(
        log_id="log-1",
        task_id="t-100",
        tool_name="read_text_file",
        redacted_arguments={"api_key": "gsk_1234567890", "path": "README.md"},
        execution_status="success",
        output_summary="OK",
    )
    await repos.audit_logs.insert_one(audit)
    stored_audit = await repos.audit_logs.get_by_id("log-1")
    assert stored_audit is not None
    assert stored_audit.redacted_arguments["api_key"] == "[REDACTED]"

    # 5. Automation logs
    auto_log = AutomationLogDocument(
        automation_id="auto-1",
        task_id="t-100",
        tool_name="browser_open",
        action_details={"url": "https://example.com"},
        permission_level="medium",
        execution_status="success",
    )
    await repos.automation_logs.insert_one(auto_log)
    assert len(await repos.automation_logs.list_by_task_id("t-100")) == 1

    # 6. Screenshots (metadata only)
    shot = ScreenshotDocument(
        screenshot_id="shot-1",
        file_path="data/automation/screenshots/test.png",
        capture_source="browser",
        metadata={"width": 1280, "height": 720},
    )
    await repos.screenshots.insert_one(shot)
    assert (await repos.screenshots.get_by_id("shot-1")) is not None

    # Shutdown closes owned client (non-owned injected client kept open unless owned)
    await repos.close()
    assert manager.is_connected is False


async def test_sqlite_migration_and_idempotent_reruns(tmp_path: Path) -> None:
    sqlite_file = tmp_path / "legacy.db"
    _create_sample_sqlite_db(sqlite_file, include_corrupt_row=False)

    settings = Settings(_env_file=None, mongodb_database="ghost_ai_mig_unit")
    manager = MongoDBManager(settings, client=_FakeAsyncMongoClient())
    repos = GhostRepositories(manager)

    report1 = await migrate_sqlite_to_mongodb(sqlite_file, repos)
    assert report1.verified is True
    assert report1.sqlite_counts == {"tasks": 1, "audit_logs": 1}
    assert report1.inserted_counts == {"tasks": 1, "conversations": 1, "audit_logs": 1}
    assert report1.skipped_existing_counts == {"tasks": 0, "conversations": 0, "audit_logs": 0}
    assert sqlite_file.exists()  # Original SQLite DB preserved

    # Rerun must not duplicate records
    report2 = await migrate_sqlite_to_mongodb(sqlite_file, repos)
    assert report2.verified is True
    assert report2.inserted_counts == {"tasks": 0, "conversations": 0, "audit_logs": 0}
    assert report2.skipped_existing_counts == {"tasks": 1, "conversations": 1, "audit_logs": 1}


async def test_sqlite_migration_reports_failed_records(tmp_path: Path) -> None:
    sqlite_file = tmp_path / "corrupt.db"
    _create_sample_sqlite_db(sqlite_file, include_corrupt_row=True)

    settings = Settings(_env_file=None, mongodb_database="ghost_ai_mig_err")
    manager = MongoDBManager(settings, client=_FakeAsyncMongoClient())
    repos = GhostRepositories(manager)

    report = await migrate_sqlite_to_mongodb(sqlite_file, repos)
    assert report.verified is False
    assert len(report.failed_records) == 1
    assert report.failed_records[0].source_id == "task-bad"
    assert report.inserted_counts["tasks"] == 1


def test_fastapi_lifespan_starts_and_closes_mongodb(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, mongodb_database="ghost_ai_fastapi_unit")
    fake_client = _FakeAsyncMongoClient()
    manager = MongoDBManager(settings, client=fake_client)
    # Mark owned so close() exercises client.aclose() on shutdown.
    manager._owns_client = True
    memory = MemoryStore(repositories=GhostRepositories(manager))

    app = create_app(
        settings=settings,
        provider_manager=ProviderManager(settings, {"ollama": _DummyProvider()}),
        memory=memory,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        headers = {"X-Ghost-Token": app.state.auth_token}
        health = client.get("/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["database"]["backend"] == "mongodb"
        assert health.json()["database"]["connected"] is True

        submitted = client.post(
            "/tasks",
            json={"prompt": "Hello", "background": False},
            headers=headers,
        )
        assert submitted.status_code == 200
        assert submitted.json()["status"] == "completed"

    assert fake_client.closed is True


# ---------------------------------------------------------------------------
# Live MongoDB integration tests (dedicated test database, cleaned up after)
# ---------------------------------------------------------------------------


_TEST_COLLECTIONS = (
    "tasks",
    "conversations",
    "memories",
    "audit_logs",
    "automation_logs",
    "screenshots",
    "vision_analyses",
)


async def _clear_test_collections(manager: MongoDBManager) -> None:
    if manager._client is None:
        return
    db = manager._client["ghost_ai_test"]
    for coll_name in _TEST_COLLECTIONS:
        await db[coll_name].delete_many({})


async def _live_mongo_available(uri: str) -> bool:
    client = AsyncMongoClient(uri, serverSelectionTimeoutMS=1500)
    try:
        res = await client["ghost_ai_test"].command("ping")
        return bool(res and res.get("ok") == 1)
    except (PyMongoError, OSError):
        return False
    finally:
        await client.aclose()


async def test_live_mongodb_integration_crud_agent_automation_and_migration(
    tmp_path: Path,
) -> None:
    uri = os.environ.get("GHOST_TEST_MONGODB_URI", "").strip()
    if not uri:
        pytest.skip("GHOST_TEST_MONGODB_URI is not set")
    if not await _live_mongo_available(uri):
        pytest.skip("MongoDB test server is not reachable via GHOST_TEST_MONGODB_URI")

    test_db_name = "ghost_ai_test"
    settings = Settings(
        _env_file=None,
        mongodb_uri=uri,
        mongodb_database=test_db_name,
        ghost_allowed_roots=str(tmp_path),
        ghost_data_dir=tmp_path / "data",
        ghost_automation_dir=tmp_path / "data" / "automation",
        ghost_log_dir=tmp_path / "logs",
    )

    manager = MongoDBManager(settings)
    repos = GhostRepositories(manager)
    memory = MemoryStore(repositories=repos)

    try:
        await memory.initialize()
        assert await memory.ping() is True
        await _clear_test_collections(manager)

        # Verify indexes exist on all 6 collections
        for coll_name in (
            "tasks",
            "conversations",
            "memories",
            "audit_logs",
            "automation_logs",
            "screenshots",
        ):
            indexes = await manager.database[coll_name].index_information()
            assert len(indexes) >= 2

        # Run AgentEngine + ToolRegistry task backed by real MongoDB
        class _ToolProvider(BaseProvider):
            name = "ollama"

            def __init__(self) -> None:
                self._turn = 0

            async def health_check(self) -> bool:
                return True

            async def generate(self, messages: list[ChatMessage], tools: Any = None) -> ProviderResponse:
                self._turn += 1
                if self._turn == 1:
                    return ProviderResponse(
                        provider="ollama",
                        model="qwen3.5:4b",
                        content="",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="get_current_time",
                                arguments={"timezone_name": "UTC"},
                            )
                        ],
                    )
                return ProviderResponse(
                    provider="ollama",
                    model="qwen3.5:4b",
                    content="Checked time and saved to MongoDB.",
                )

            async def stream(self, messages: list[ChatMessage], tools: Any = None):
                raise NotImplementedError

        tools = create_default_tool_registry(settings.allowed_roots)
        guard = AutomationPermissionGuard(settings)
        executor = AutomationExecutor(
            settings,
            guard,
            PlaywrightBrowserAdapter(settings, guard),
            WindowsDesktopAdapter(settings, guard),
            memory=memory,
        )
        register_automation_tools(tools, executor)

        engine = AgentEngine(
            ProviderManager(settings, {"ollama": _ToolProvider()}),
            tools,
            planner=TaskPlanner(enable_llm_planning=False),
            memory=memory,
            settings=settings,
        )
        record = await engine.run_task("Check UTC time")
        assert record.status == "completed"
        assert (await repos.tasks.get_by_id(record.task_id)) is not None
        assert (await repos.conversations.get_by_id(f"conv-{record.task_id}")) is not None
        assert len(await repos.audit_logs.list_by_task_id(record.task_id)) == 1

        # Verify SQLite migration into real MongoDB + idempotent rerun
        sqlite_file = tmp_path / "source.db"
        _create_sample_sqlite_db(sqlite_file)
        mig1 = await migrate_sqlite_to_mongodb(sqlite_file, repos)
        assert mig1.verified is True
        assert mig1.inserted_counts == {"tasks": 1, "conversations": 1, "audit_logs": 1}

        mig2 = await migrate_sqlite_to_mongodb(sqlite_file, repos)
        assert mig2.verified is True
        assert mig2.skipped_existing_counts == {"tasks": 1, "conversations": 1, "audit_logs": 1}
    finally:
        try:
            await _clear_test_collections(manager)
        except PyMongoError:
            pass
        await memory.close()
