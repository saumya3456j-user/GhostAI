"""Repository-backed persistence facade for tasks, conversations, memories, and logs."""

import json
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ghost_ai.config.settings import Settings
from ghost_ai.db.connection import MongoDBManager
from ghost_ai.db.models import (
    AuditLogDocument,
    AutomationLogDocument,
    MemoryDocument,
    ScreenshotDocument,
    TaskDocument,
    TaskStatus,
    VisionAnalysisDocument,
    ensure_utc,
    sanitize_payload,
    to_utc_iso,
    utc_now,
)
from ghost_ai.db.repositories import GhostRepositories
from ghost_ai.providers.base import ChatMessage


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return utc_now().isoformat()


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
    conversation_id: str | None = None
    pending_confirmation: dict[str, Any] | None = None
    tainted: bool = False
    has_local_sensitive_data: bool = False
    progress_message: str = "Queued"
    final_result: str | None = None
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    completed_at: str | None = None


class AuditLogEntry(BaseModel):
    """Audit trail entry written for every tool validation or execution attempt."""

    log_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    task_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: Literal["success", "error", "denied", "timeout", "confirmation_required"]
    output_summary: str
    error_info: str | None = None
    duration_ms: int = 0
    created_at: str = Field(default_factory=utc_now_iso)


class AutomationLogEntry(BaseModel):
    """Audit entry for browser and desktop automation actions."""

    automation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    task_id: str = "automation"
    tool_name: str
    action_details: dict[str, Any] = Field(default_factory=dict)
    permission_level: Literal["low", "medium", "high"] = "medium"
    execution_status: Literal["success", "error", "denied", "timeout", "confirmation_required"]
    error_info: str | None = None
    duration_ms: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)


class ScreenshotMetadataEntry(BaseModel):
    """Metadata record for a screenshot file stored on disk."""

    screenshot_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    file_path: str
    capture_source: Literal["browser", "desktop"]
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class MemoryStore:
    """Persistence facade delegating to MongoDB GhostRepositories.

    When instantiated with only a legacy ``db_path`` (without MongoDB repositories),
    it stores non-SQLite JSON state at that path so isolated unit tests remain
    independent of a running MongoDB daemon.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        repositories: GhostRepositories | None = None,
    ) -> None:
        self._db_path = db_path
        self._repos = repositories
        self._initialized = False

    @classmethod
    def from_settings(cls, settings: Settings, *, client: Any | None = None) -> "MemoryStore":
        """Create a MongoDB-backed MemoryStore from application Settings."""
        manager = MongoDBManager(settings, client=client)
        repos = GhostRepositories(manager)
        return cls(repositories=repos)

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    @property
    def repositories(self) -> GhostRepositories | None:
        return self._repos

    @property
    def uses_mongodb(self) -> bool:
        return self._repos is not None

    def _local_state_path(self) -> Path:
        assert self._db_path is not None
        return self._db_path

    def _read_local_state(self) -> dict[str, Any]:
        path = self._local_state_path()
        if not path.exists():
            return {
                "tasks": {},
                "conversations": {},
                "memories": {},
                "audit_logs": [],
                "automation_logs": [],
                "screenshots": [],
            }
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_local_state(self, state: dict[str, Any]) -> None:
        path = self._local_state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(sanitize_payload(state), default=str), encoding="utf-8")

    async def initialize(self) -> None:
        """Initialize MongoDB connection & indexes (or local test JSON store)."""
        if self._repos is not None:
            await self._repos.initialize()
            self._initialized = True
            return
        if self._db_path is not None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            if not self._db_path.exists():
                self._write_local_state(
                    {
                        "tasks": {},
                        "conversations": {},
                        "memories": {},
                        "audit_logs": [],
                        "automation_logs": [],
                        "screenshots": [],
                    }
                )
        self._initialized = True

    async def ping(self) -> bool:
        """Check database connectivity."""
        if self._repos is not None:
            return await self._repos.ping()
        return self._initialized

    async def close(self) -> None:
        """Close underlying database connections cleanly."""
        if self._repos is not None:
            await self._repos.close()
        self._initialized = False

    def _record_to_doc(self, record: TaskRecord) -> TaskDocument:
        return TaskDocument(
            task_id=record.task_id,
            user_request=record.user_request,
            planned_steps=record.planned_steps,
            tool_calls=[tc.model_dump() for tc in record.tool_calls],
            messages=record.messages,
            status=record.status,
            progress=record.progress_message,
            final_result=record.final_result,
            error_message=record.error_message,
            provider=record.provider_used,
            model=record.model_used,
            conversation_id=record.conversation_id or f"conv-{record.task_id}",
            pending_confirmation=record.pending_confirmation,
            tainted=record.tainted,
            has_local_sensitive_data=record.has_local_sensitive_data,
            created_at=ensure_utc(record.created_at),
            updated_at=ensure_utc(record.updated_at),
            completed_at=ensure_utc(record.completed_at) if record.completed_at else None,
        )

    def _doc_to_record(self, doc: TaskDocument) -> TaskRecord:
        return TaskRecord(
            task_id=doc.task_id,
            user_request=doc.user_request,
            status=doc.status,
            planned_steps=doc.planned_steps,
            tool_calls=[ToolExecutionRecord.model_validate(tc) for tc in doc.tool_calls],
            messages=doc.messages,
            provider_used=doc.provider,
            model_used=doc.model,
            conversation_id=doc.conversation_id,
            pending_confirmation=doc.pending_confirmation,
            tainted=doc.tainted,
            has_local_sensitive_data=doc.has_local_sensitive_data,
            progress_message=doc.progress,
            final_result=doc.final_result,
            error_message=doc.error_message,
            created_at=to_utc_iso(doc.created_at) or utc_now_iso(),
            updated_at=to_utc_iso(doc.updated_at) or utc_now_iso(),
            completed_at=to_utc_iso(doc.completed_at),
        )

    async def create_task(self, record: TaskRecord) -> TaskRecord:
        """Persist a newly created task and optional conversation messages."""
        if not record.conversation_id:
            record.conversation_id = f"conv-{record.task_id}"
        if self._repos is not None:
            doc = self._record_to_doc(record)
            await self._repos.tasks.insert_one(doc)
            if record.messages:
                await self._repos.conversations.upsert_for_task(
                    conversation_id=record.conversation_id,
                    messages=record.messages,
                    task_id=record.task_id,
                )
            return record

        await self.initialize()
        state = self._read_local_state()
        state["tasks"][record.task_id] = record.model_dump()
        self._write_local_state(state)
        return record

    async def update_task(self, record: TaskRecord) -> TaskRecord:
        """Update an existing task record and sync its linked conversation."""
        record.updated_at = utc_now_iso()
        if not record.conversation_id:
            record.conversation_id = f"conv-{record.task_id}"

        if self._repos is not None:
            doc = self._record_to_doc(record)
            await self._repos.tasks.replace_one(doc)
            if record.messages:
                await self._repos.conversations.upsert_for_task(
                    conversation_id=record.conversation_id,
                    messages=record.messages,
                    task_id=record.task_id,
                )
            return record

        await self.initialize()
        state = self._read_local_state()
        state["tasks"][record.task_id] = record.model_dump()
        if record.messages:
            state["conversations"][record.conversation_id] = {
                "conversation_id": record.conversation_id,
                "messages": [m.model_dump() for m in record.messages],
                "task_ids": [record.task_id],
                "updated_at": record.updated_at,
            }
        self._write_local_state(state)
        return record

    async def get_task(self, task_id: str) -> TaskRecord | None:
        """Retrieve a task by task_id."""
        if self._repos is not None:
            doc = await self._repos.tasks.get_by_id(task_id)
            return self._doc_to_record(doc) if doc is not None else None

        await self.initialize()
        raw = self._read_local_state()["tasks"].get(task_id)
        return TaskRecord.model_validate(raw) if raw is not None else None

    async def list_tasks(self, limit: int = 20) -> list[TaskRecord]:
        """List recent tasks newest-first."""
        if self._repos is not None:
            docs = await self._repos.tasks.list_recent(limit=limit)
            return [self._doc_to_record(doc) for doc in docs]

        await self.initialize()
        items = [
            TaskRecord.model_validate(raw)
            for raw in self._read_local_state()["tasks"].values()
        ]
        items.sort(key=lambda t: t.created_at, reverse=True)
        return items[: max(1, min(limit, 100))]

    async def append_audit_log(self, entry: AuditLogEntry) -> None:
        """Persist a sanitized audit entry for a tool execution attempt."""
        if self._repos is not None:
            doc = AuditLogDocument(
                log_id=entry.log_id,
                task_id=entry.task_id,
                tool_name=entry.tool_name,
                redacted_arguments=sanitize_payload(entry.arguments),
                execution_status=entry.status,
                error_info=entry.error_info
                or (entry.output_summary if entry.status != "success" else None),
                output_summary=str(sanitize_payload(entry.output_summary))[:1000],
                duration_ms=entry.duration_ms,
                timestamp=ensure_utc(entry.created_at),
            )
            await self._repos.audit_logs.insert_one(doc)
            return

        await self.initialize()
        state = self._read_local_state()
        state["audit_logs"].append(sanitize_payload(entry.model_dump()))
        self._write_local_state(state)

    async def get_audit_logs(self, task_id: str) -> list[AuditLogEntry]:
        """Fetch audit logs associated with a task_id."""
        if self._repos is not None:
            docs = await self._repos.audit_logs.list_by_task_id(task_id)
            return [
                AuditLogEntry(
                    log_id=doc.log_id,
                    task_id=doc.task_id,
                    tool_name=doc.tool_name,
                    arguments=doc.redacted_arguments,
                    status=doc.execution_status,
                    output_summary=doc.output_summary or (doc.error_info or ""),
                    error_info=doc.error_info,
                    duration_ms=doc.duration_ms,
                    created_at=to_utc_iso(doc.timestamp) or utc_now_iso(),
                )
                for doc in docs
            ]

        await self.initialize()
        return [
            AuditLogEntry.model_validate(item)
            for item in self._read_local_state()["audit_logs"]
            if item.get("task_id") == task_id
        ]

    async def append_automation_log(self, entry: AutomationLogEntry) -> None:
        """Persist a structured automation audit record."""
        if self._repos is not None:
            doc = AutomationLogDocument(
                automation_id=entry.automation_id,
                task_id=entry.task_id,
                tool_name=entry.tool_name,
                action_details=sanitize_payload(entry.action_details),
                permission_level=entry.permission_level,
                execution_status=entry.execution_status,
                error_info=entry.error_info,
                duration_ms=entry.duration_ms,
                timestamp=ensure_utc(entry.timestamp),
            )
            await self._repos.automation_logs.insert_one(doc)
            return

        await self.initialize()
        state = self._read_local_state()
        state["automation_logs"].append(sanitize_payload(entry.model_dump()))
        self._write_local_state(state)

    async def record_screenshot(
        self, entry: ScreenshotMetadataEntry
    ) -> ScreenshotMetadataEntry:
        """Store screenshot path and metadata (never large image binaries)."""
        if self._repos is not None:
            doc = ScreenshotDocument(
                screenshot_id=entry.screenshot_id,
                file_path=entry.file_path,
                capture_source=entry.capture_source,
                metadata=sanitize_payload(entry.metadata),
                timestamp=ensure_utc(entry.timestamp),
            )
            await self._repos.screenshots.insert_one(doc)
            return entry

        await self.initialize()
        state = self._read_local_state()
        state["screenshots"].append(sanitize_payload(entry.model_dump()))
        self._write_local_state(state)
        return entry

    async def find_screenshot_by_sha256(self, sha256: str) -> ScreenshotMetadataEntry | None:
        """Find an existing screenshot record matching a SHA-256 hash to avoid duplicates."""
        if self._repos is not None:
            doc = await self._repos.screenshots.find_by_sha256(sha256)
            if doc is None:
                return None
            return ScreenshotMetadataEntry(
                screenshot_id=doc.screenshot_id,
                file_path=doc.file_path,
                capture_source=doc.capture_source,
                metadata=doc.metadata,
                timestamp=to_utc_iso(doc.timestamp) or utc_now_iso(),
            )

        await self.initialize()
        for raw in reversed(self._read_local_state().get("screenshots", [])):
            if raw.get("metadata", {}).get("sha256") == sha256:
                return ScreenshotMetadataEntry.model_validate(raw)
        return None

    async def get_screenshot(self, screenshot_id: str) -> ScreenshotMetadataEntry | None:
        """Retrieve screenshot metadata by screenshot_id."""
        if self._repos is not None:
            doc = await self._repos.screenshots.get_by_id(screenshot_id)
            if doc is None:
                return None
            return ScreenshotMetadataEntry(
                screenshot_id=doc.screenshot_id,
                file_path=doc.file_path,
                capture_source=doc.capture_source,
                metadata=doc.metadata,
                timestamp=to_utc_iso(doc.timestamp) or utc_now_iso(),
            )

        await self.initialize()
        for raw in self._read_local_state().get("screenshots", []):
            if raw.get("screenshot_id") == screenshot_id:
                return ScreenshotMetadataEntry.model_validate(raw)
        return None

    async def list_screenshots(self, limit: int = 20) -> list[ScreenshotMetadataEntry]:
        """List recent screenshot metadata entries newest-first."""
        if self._repos is not None:
            docs = await self._repos.screenshots.list_recent(limit=limit)
            return [
                ScreenshotMetadataEntry(
                    screenshot_id=doc.screenshot_id,
                    file_path=doc.file_path,
                    capture_source=doc.capture_source,
                    metadata=doc.metadata,
                    timestamp=to_utc_iso(doc.timestamp) or utc_now_iso(),
                )
                for doc in docs
            ]

        await self.initialize()
        items = [
            ScreenshotMetadataEntry.model_validate(raw)
            for raw in self._read_local_state().get("screenshots", [])
        ]
        items.sort(key=lambda s: s.timestamp, reverse=True)
        return items[:limit]

    async def save_vision_analysis(
        self, doc: VisionAnalysisDocument
    ) -> VisionAnalysisDocument:
        """Persist structured OCR, element detections, and analysis summary."""
        sanitized = VisionAnalysisDocument(
            analysis_id=doc.analysis_id,
            screenshot_id=doc.screenshot_id,
            application=doc.application,
            visible_text=sanitize_payload(doc.visible_text),
            ocr_lines=sanitize_payload(doc.ocr_lines),
            ocr_language=doc.ocr_language,
            elements=sanitize_payload(doc.elements),
            analysis_summary=str(sanitize_payload(doc.analysis_summary)),
            vlm_provider=doc.vlm_provider,
            vlm_model=doc.vlm_model,
            timestamp=ensure_utc(doc.timestamp),
        )
        if self._repos is not None:
            return await self._repos.vision_analyses.replace_one(sanitized)

        await self.initialize()
        state = self._read_local_state()
        analyses = state.setdefault("vision_analyses", {})
        analyses[sanitized.analysis_id] = sanitized.model_dump(mode="json")
        self._write_local_state(state)
        return sanitized

    async def get_vision_analysis(self, analysis_id: str) -> VisionAnalysisDocument | None:
        """Retrieve a VisionAnalysisDocument by analysis_id."""
        if self._repos is not None:
            return await self._repos.vision_analyses.get_by_id(analysis_id)

        await self.initialize()
        raw = self._read_local_state().get("vision_analyses", {}).get(analysis_id)
        return VisionAnalysisDocument.model_validate(raw) if raw is not None else None

    async def get_vision_analysis_by_screenshot(
        self, screenshot_id: str
    ) -> VisionAnalysisDocument | None:
        """Retrieve the latest VisionAnalysisDocument for a screenshot_id."""
        if self._repos is not None:
            return await self._repos.vision_analyses.get_by_screenshot_id(screenshot_id)

        await self.initialize()
        matches = [
            VisionAnalysisDocument.model_validate(raw)
            for raw in self._read_local_state().get("vision_analyses", {}).values()
            if raw.get("screenshot_id") == screenshot_id
        ]
        matches.sort(key=lambda a: a.timestamp, reverse=True)
        return matches[0] if matches else None

    async def save_memory(
        self,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
        memory_id: str | None = None,
    ) -> MemoryDocument:
        """Persist a long-term memory entry."""
        doc = MemoryDocument(
            memory_id=memory_id or uuid.uuid4().hex[:16],
            content=content,
            metadata=sanitize_payload(metadata or {}),
        )
        if self._repos is not None:
            return await self._repos.memories.replace_one(doc)

        await self.initialize()
        state = self._read_local_state()
        state["memories"][doc.memory_id] = doc.model_dump(mode="json")
        self._write_local_state(state)
        return doc
