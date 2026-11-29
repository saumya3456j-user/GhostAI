"""SQLite-backed memory, task state persistence, and tool audit logging."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import aiosqlite
from pydantic import BaseModel, Field

from ghost_ai.providers.base import ChatMessage, sanitize_error_message

TaskStatus = Literal[
    "pending",
    "planning",
    "running",
    "waiting_confirmation",
    "completed",
    "failed",
    "cancelled",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


class ToolExecutionRecord(BaseModel):
    """Persisted record of a single tool invocation within a task."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)


class TaskRecord(BaseModel):
    """Persistent representation of a Ghost AI user task."""

    task_id: str
    user_request: str
    status: TaskStatus = "pending"
    planned_steps: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolExecutionRecord] = Field(default_factory=list)
    messages: list[ChatMessage] = Field(default_factory=list)
    provider_used: str | None = None
    model_used: str | None = None
    progress_message: str = "Queued"
    final_result: str | None = None
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None


class AuditLogEntry(BaseModel):
    """Audit trail entry written for every tool validation or execution attempt."""

    task_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["success", "error", "denied", "timeout", "confirmation_required"]
    output_summary: str
    duration_ms: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


class MemoryStore:
    """Manages persistent conversation history, task state, and audit logs in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._initialized = False

    @property
    def db_path(self) -> Path:
        return self._db_path

    async def initialize(self) -> None:
        """Create database parent directories and SQLite schema if not present."""
        if self._initialized and self._db_path.exists():
            return
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute("PRAGMA journal_mode=WAL;")
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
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
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tasks_created_at
                ON tasks (created_at DESC);
                """
            )
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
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
            await db.commit()
        self._initialized = True

    async def create_task(self, record: TaskRecord) -> TaskRecord:
        """Insert a new task record into SQLite."""
        await self.initialize()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO tasks (
                    task_id, user_request, status, planned_steps_json, tool_calls_json,
                    messages_json, provider_used, model_used, progress_message,
                    final_result, error_message, created_at, updated_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.task_id,
                    record.user_request,
                    record.status,
                    json.dumps(record.planned_steps),
                    json.dumps([tc.model_dump() for tc in record.tool_calls]),
                    json.dumps([msg.model_dump() for msg in record.messages]),
                    record.provider_used,
                    record.model_used,
                    record.progress_message,
                    record.final_result,
                    record.error_message,
                    record.created_at,
                    record.updated_at,
                    record.completed_at,
                ),
            )
            await db.commit()
        return record

    async def update_task(self, record: TaskRecord) -> TaskRecord:
        """Persist updated state, plan steps, tool calls, and results for a task."""
        await self.initialize()
        record.updated_at = utc_now_iso()
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                UPDATE tasks SET
                    status = ?,
                    planned_steps_json = ?,
                    tool_calls_json = ?,
                    messages_json = ?,
                    provider_used = ?,
                    model_used = ?,
                    progress_message = ?,
                    final_result = ?,
                    error_message = ?,
                    updated_at = ?,
                    completed_at = ?
                WHERE task_id = ?;
                """,
                (
                    record.status,
                    json.dumps(record.planned_steps),
                    json.dumps([tc.model_dump() for tc in record.tool_calls]),
                    json.dumps([msg.model_dump() for msg in record.messages]),
                    record.provider_used,
                    record.model_used,
                    record.progress_message,
                    record.final_result,
                    record.error_message,
                    record.updated_at,
                    record.completed_at,
                    record.task_id,
                ),
            )
            await db.commit()
        return record

    def _row_to_task(self, row: aiosqlite.Row) -> TaskRecord:
        return TaskRecord(
            task_id=row["task_id"],
            user_request=row["user_request"],
            status=row["status"],
            planned_steps=json.loads(row["planned_steps_json"]),
            tool_calls=[
                ToolExecutionRecord.model_validate(item)
                for item in json.loads(row["tool_calls_json"])
            ],
            messages=[
                ChatMessage.model_validate(item)
                for item in json.loads(row["messages_json"])
            ],
            provider_used=row["provider_used"],
            model_used=row["model_used"],
            progress_message=row["progress_message"],
            final_result=row["final_result"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
        )

    async def get_task(self, task_id: str) -> TaskRecord | None:
        """Fetch a task by ID, or return None if not found."""
        await self.initialize()
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM tasks WHERE task_id = ?;", (task_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return self._row_to_task(row) if row is not None else None

    async def list_tasks(self, limit: int = 20) -> list[TaskRecord]:
        """Return recent tasks ordered newest-first."""
        await self.initialize()
        safe_limit = max(1, min(limit, 100))
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?;",
                (safe_limit,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [self._row_to_task(row) for row in rows]

    async def append_audit_log(self, entry: AuditLogEntry) -> None:
        """Persist a sanitized audit record for a tool execution attempt."""
        await self.initialize()
        sanitized_args = sanitize_error_message(json.dumps(entry.arguments))
        sanitized_summary = sanitize_error_message(entry.output_summary)[:1000]
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(
                """
                INSERT INTO audit_logs (
                    task_id, tool_name, arguments_json, status,
                    output_summary, duration_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    entry.task_id,
                    entry.tool_name,
                    sanitized_args,
                    entry.status,
                    sanitized_summary,
                    entry.duration_ms,
                    entry.created_at,
                ),
            )
            await db.commit()

    async def get_audit_logs(self, task_id: str) -> list[AuditLogEntry]:
        """Fetch all audit trail entries for a task."""
        await self.initialize()
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM audit_logs WHERE task_id = ? ORDER BY id ASC;",
                (task_id,),
            ) as cursor:
                rows = await cursor.fetchall()
                return [
                    AuditLogEntry(
                        task_id=row["task_id"],
                        tool_name=row["tool_name"],
                        arguments=json.loads(row["arguments_json"]),
                        status=row["status"],
                        output_summary=row["output_summary"],
                        duration_ms=row["duration_ms"],
                        created_at=row["created_at"],
                    )
                    for row in rows
                ]
