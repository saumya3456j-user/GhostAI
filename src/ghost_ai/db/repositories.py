"""Repository pattern implementations for Ghost AI MongoDB collections."""

from typing import Any

from pydantic import BaseModel
from pymongo import ASCENDING, DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

from ghost_ai.db.connection import MongoDBManager
from ghost_ai.db.exceptions import DatabaseConnectionError, DuplicateRecordError
from ghost_ai.db.models import (
    AuditLogDocument,
    AutomationLogDocument,
    ConversationDocument,
    MemoryDocument,
    ScreenshotDocument,
    TaskDocument,
    VisionAnalysisDocument,
    sanitize_payload,
    utc_now,
)
from ghost_ai.providers.base import ChatMessage


class BaseRepository[ModelT: BaseModel]:
    """Shared async CRUD helpers for a typed MongoDB collection."""

    collection_name: str
    id_field: str
    model_cls: type[ModelT]

    def __init__(self, manager: MongoDBManager) -> None:
        self._manager = manager

    @property
    def _collection(self) -> Any:
        return self._manager.database[self.collection_name]

    def _to_doc(self, model: ModelT) -> dict[str, Any]:
        payload = model.model_dump()
        return sanitize_payload(payload)

    def _from_doc(self, raw: dict[str, Any]) -> ModelT:
        clean = {k: v for k, v in raw.items() if k != "_id"}
        return self.model_cls.model_validate(clean)

    async def insert_one(self, model: ModelT) -> ModelT:
        """Insert a new document, raising DuplicateRecordError on duplicate unique ID."""
        try:
            await self._collection.insert_one(self._to_doc(model))
            return model
        except DuplicateKeyError as exc:
            record_id = getattr(model, self.id_field, "unknown")
            raise DuplicateRecordError(
                f"Duplicate {self.collection_name} record for {self.id_field}='{record_id}'."
            ) from exc
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB insert failed on '{self.collection_name}': {exc}"
            ) from exc

    async def upsert_one(self, model: ModelT) -> tuple[ModelT, bool]:
        """Insert if absent without overwriting existing unique IDs; returns (model, inserted)."""
        record_id = getattr(model, self.id_field)
        try:
            result = await self._collection.update_one(
                {self.id_field: record_id},
                {"$setOnInsert": self._to_doc(model)},
                upsert=True,
            )
            return model, bool(result.upserted_id is not None)
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB upsert failed on '{self.collection_name}': {exc}"
            ) from exc

    async def replace_one(self, model: ModelT) -> ModelT:
        """Replace or upsert an existing document keyed by id_field."""
        record_id = getattr(model, self.id_field)
        try:
            await self._collection.replace_one(
                {self.id_field: record_id},
                self._to_doc(model),
                upsert=True,
            )
            return model
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB replace failed on '{self.collection_name}': {exc}"
            ) from exc

    async def get_by_id(self, record_id: str) -> ModelT | None:
        """Fetch a single document by its canonical ID field."""
        try:
            raw = await self._collection.find_one({self.id_field: record_id})
            return self._from_doc(raw) if raw is not None else None
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB read failed on '{self.collection_name}': {exc}"
            ) from exc

    async def list_sorted(
        self,
        *,
        filter_query: dict[str, Any] | None = None,
        sort_field: str,
        direction: int = DESCENDING,
        limit: int = 20,
    ) -> list[ModelT]:
        """Return matching documents ordered by sort_field."""
        safe_limit = max(1, min(limit, 500))
        try:
            cursor = (
                self._collection.find(filter_query or {})
                .sort(sort_field, direction)
                .limit(safe_limit)
            )
            docs = await cursor.to_list(length=safe_limit)
            return [self._from_doc(doc) for doc in docs]
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB query failed on '{self.collection_name}': {exc}"
            ) from exc

    async def count(self, filter_query: dict[str, Any] | None = None) -> int:
        """Count matching documents in the collection."""
        try:
            return int(await self._collection.count_documents(filter_query or {}))
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB count failed on '{self.collection_name}': {exc}"
            ) from exc

    async def delete_by_id(self, record_id: str) -> bool:
        """Delete a document by its canonical ID field."""
        try:
            res = await self._collection.delete_one({self.id_field: record_id})
            return bool(res.deleted_count > 0)
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB delete failed on '{self.collection_name}': {exc}"
            ) from exc


class TaskRepository(BaseRepository[TaskDocument]):
    collection_name = "tasks"
    id_field = "task_id"
    model_cls = TaskDocument

    async def list_recent(self, limit: int = 20) -> list[TaskDocument]:
        return await self.list_sorted(sort_field="created_at", direction=DESCENDING, limit=limit)


class ConversationRepository(BaseRepository[ConversationDocument]):
    collection_name = "conversations"
    id_field = "conversation_id"
    model_cls = ConversationDocument

    async def upsert_for_task(
        self,
        *,
        conversation_id: str,
        messages: list[ChatMessage],
        task_id: str,
    ) -> ConversationDocument:
        """Create or update a conversation with the latest messages and task ID link."""
        now = utc_now()
        try:
            existing = await self.get_by_id(conversation_id)
            if existing is None:
                doc = ConversationDocument(
                    conversation_id=conversation_id,
                    messages=list(messages),
                    task_ids=[task_id],
                    created_at=now,
                    updated_at=now,
                )
                await self.insert_one(doc)
                return doc

            task_ids = list(existing.task_ids)
            if task_id not in task_ids:
                task_ids.append(task_id)
            updated = ConversationDocument(
                conversation_id=conversation_id,
                messages=list(messages),
                task_ids=task_ids,
                created_at=existing.created_at,
                updated_at=now,
            )
            return await self.replace_one(updated)
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB conversation update failed: {exc}"
            ) from exc

    async def list_recent(self, limit: int = 20) -> list[ConversationDocument]:
        return await self.list_sorted(sort_field="updated_at", direction=DESCENDING, limit=limit)


class MemoryRepository(BaseRepository[MemoryDocument]):
    collection_name = "memories"
    id_field = "memory_id"
    model_cls = MemoryDocument

    async def list_recent(self, limit: int = 50) -> list[MemoryDocument]:
        return await self.list_sorted(sort_field="created_at", direction=DESCENDING, limit=limit)


class AuditLogRepository(BaseRepository[AuditLogDocument]):
    collection_name = "audit_logs"
    id_field = "log_id"
    model_cls = AuditLogDocument

    async def list_by_task_id(self, task_id: str, limit: int = 200) -> list[AuditLogDocument]:
        return await self.list_sorted(
            filter_query={"task_id": task_id},
            sort_field="timestamp",
            direction=ASCENDING,
            limit=limit,
        )


class AutomationLogRepository(BaseRepository[AutomationLogDocument]):
    collection_name = "automation_logs"
    id_field = "automation_id"
    model_cls = AutomationLogDocument

    async def list_by_task_id(self, task_id: str, limit: int = 200) -> list[AutomationLogDocument]:
        return await self.list_sorted(
            filter_query={"task_id": task_id},
            sort_field="timestamp",
            direction=DESCENDING,
            limit=limit,
        )


class ScreenshotRepository(BaseRepository[ScreenshotDocument]):
    collection_name = "screenshots"
    id_field = "screenshot_id"
    model_cls = ScreenshotDocument

    async def find_by_sha256(self, sha256: str) -> ScreenshotDocument | None:
        try:
            raw = await self._collection.find_one({"metadata.sha256": sha256})
            return self._from_doc(raw) if raw is not None else None
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"MongoDB screenshot hash lookup failed: {exc}"
            ) from exc

    async def list_recent(self, limit: int = 50) -> list[ScreenshotDocument]:
        return await self.list_sorted(sort_field="timestamp", direction=DESCENDING, limit=limit)


class VisionAnalysisRepository(BaseRepository[VisionAnalysisDocument]):
    collection_name = "vision_analyses"
    id_field = "analysis_id"
    model_cls = VisionAnalysisDocument

    async def get_by_screenshot_id(self, screenshot_id: str) -> VisionAnalysisDocument | None:
        docs = await self.list_sorted(
            filter_query={"screenshot_id": screenshot_id},
            sort_field="timestamp",
            direction=DESCENDING,
            limit=1,
        )
        return docs[0] if docs else None

    async def list_recent(self, limit: int = 50) -> list[VisionAnalysisDocument]:
        return await self.list_sorted(sort_field="timestamp", direction=DESCENDING, limit=limit)


class GhostRepositories:
    """Aggregates all Ghost AI MongoDB repositories and connection lifecycle."""

    def __init__(self, manager: MongoDBManager) -> None:
        self.manager = manager
        self.tasks = TaskRepository(manager)
        self.conversations = ConversationRepository(manager)
        self.memories = MemoryRepository(manager)
        self.audit_logs = AuditLogRepository(manager)
        self.automation_logs = AutomationLogRepository(manager)
        self.screenshots = ScreenshotRepository(manager)
        self.vision_analyses = VisionAnalysisRepository(manager)

    async def initialize(self) -> None:
        await self.manager.connect()

    async def ping(self) -> bool:
        return await self.manager.ping()

    async def close(self) -> None:
        await self.manager.close()
