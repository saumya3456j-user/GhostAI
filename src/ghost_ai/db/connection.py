"""Async MongoDB connection manager using PyMongo's native AsyncMongoClient."""

import logging
from typing import Any

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient, IndexModel
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from ghost_ai.config.settings import Settings
from ghost_ai.db.exceptions import DatabaseConnectionError, mask_mongodb_uri

logger = logging.getLogger("ghost_ai.db.connection")


class MongoDBManager:
    """Manages AsyncMongoClient lifecycle, health checks, and collection indexes."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._owns_client = client is None
        self._connected = False
        self._indexes_initialized = False

    @property
    def database_name(self) -> str:
        return self._settings.mongodb_database

    @property
    def safe_uri(self) -> str:
        return mask_mongodb_uri(self._settings.mongodb_uri)

    @property
    def is_connected(self) -> bool:
        return self._connected and self._client is not None

    @property
    def database(self) -> AsyncDatabase[dict[str, Any]]:
        """Return the active AsyncDatabase handle, connecting lazily if needed."""
        if self._client is None:
            self._client = AsyncMongoClient(
                self._settings.mongodb_uri,
                tz_aware=True,
                serverSelectionTimeoutMS=self._settings.mongodb_connect_timeout_ms,
                connectTimeoutMS=self._settings.mongodb_connect_timeout_ms,
            )
            self._owns_client = True
        return self._client[self._settings.mongodb_database]

    async def connect(self) -> AsyncDatabase[dict[str, Any]]:
        """Initialize the AsyncMongoClient, verify connectivity via ping, and create indexes."""
        db = self.database
        try:
            assert self._client is not None
            await self._client.admin.command("ping")
            self._connected = True
            if not self._indexes_initialized:
                await self.initialize_indexes()
            logger.info(
                "Connected to MongoDB database=%s uri=%s",
                self._settings.mongodb_database,
                self.safe_uri,
            )
            return db
        except PyMongoError as exc:
            self._connected = False
            raise DatabaseConnectionError(
                f"Failed to connect to MongoDB at {self.safe_uri}: {exc}"
            ) from exc

    async def ping(self) -> bool:
        """Return True if MongoDB responds to an admin ping command."""
        try:
            if self._client is None:
                _ = self.database
            assert self._client is not None
            res = await self._client.admin.command("ping")
            ok = bool(res and res.get("ok") == 1)
            self._connected = ok
            return ok
        except PyMongoError:
            self._connected = False
            return False

    async def initialize_indexes(self) -> None:
        """Create idempotent indexes for all six Ghost AI collections."""
        db = self.database
        index_specs: dict[str, list[IndexModel]] = {
            "tasks": [
                IndexModel([("task_id", ASCENDING)], unique=True, name="uq_tasks_task_id"),
                IndexModel([("status", ASCENDING)], name="idx_tasks_status"),
                IndexModel([("created_at", DESCENDING)], name="idx_tasks_created_at"),
                IndexModel([("conversation_id", ASCENDING)], name="idx_tasks_conversation_id"),
            ],
            "conversations": [
                IndexModel(
                    [("conversation_id", ASCENDING)],
                    unique=True,
                    name="uq_conversations_conversation_id",
                ),
                IndexModel([("task_ids", ASCENDING)], name="idx_conversations_task_ids"),
                IndexModel([("updated_at", DESCENDING)], name="idx_conversations_updated_at"),
            ],
            "memories": [
                IndexModel([("memory_id", ASCENDING)], unique=True, name="uq_memories_memory_id"),
                IndexModel([("created_at", DESCENDING)], name="idx_memories_created_at"),
            ],
            "audit_logs": [
                IndexModel([("log_id", ASCENDING)], unique=True, name="uq_audit_logs_log_id"),
                IndexModel(
                    [("task_id", ASCENDING), ("timestamp", ASCENDING)],
                    name="idx_audit_logs_task_ts",
                ),
                IndexModel([("tool_name", ASCENDING)], name="idx_audit_logs_tool_name"),
            ],
            "automation_logs": [
                IndexModel(
                    [("automation_id", ASCENDING)],
                    unique=True,
                    name="uq_automation_logs_automation_id",
                ),
                IndexModel(
                    [("task_id", ASCENDING), ("timestamp", DESCENDING)],
                    name="idx_automation_logs_task_ts",
                ),
                IndexModel([("tool_name", ASCENDING)], name="idx_automation_logs_tool_name"),
            ],
            "screenshots": [
                IndexModel(
                    [("screenshot_id", ASCENDING)],
                    unique=True,
                    name="uq_screenshots_screenshot_id",
                ),
                IndexModel([("timestamp", DESCENDING)], name="idx_screenshots_timestamp"),
                IndexModel([("capture_source", ASCENDING)], name="idx_screenshots_source"),
                IndexModel([("metadata.sha256", ASCENDING)], name="idx_screenshots_sha256"),
            ],
            "vision_analyses": [
                IndexModel(
                    [("analysis_id", ASCENDING)],
                    unique=True,
                    name="uq_vision_analyses_analysis_id",
                ),
                IndexModel(
                    [("screenshot_id", ASCENDING)],
                    name="idx_vision_analyses_screenshot_id",
                ),
                IndexModel([("timestamp", DESCENDING)], name="idx_vision_analyses_timestamp"),
            ],
        }
        try:
            for collection_name, indexes in index_specs.items():
                await db[collection_name].create_indexes(indexes)
            self._indexes_initialized = True
        except PyMongoError as exc:
            raise DatabaseConnectionError(
                f"Failed to initialize MongoDB indexes: {exc}"
            ) from exc

    async def close(self) -> None:
        """Close the AsyncMongoClient cleanly on application shutdown."""
        if self._client is not None and self._owns_client:
            try:
                await self._client.aclose()
            except PyMongoError as exc:
                logger.warning("Error closing MongoDB client: %s", exc)
        self._client = None
        self._connected = False
        self._indexes_initialized = False
