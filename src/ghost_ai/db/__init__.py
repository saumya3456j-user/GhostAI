"""MongoDB database connection management, models, repositories, and SQLite migration."""

from ghost_ai.db.connection import MongoDBManager
from ghost_ai.db.exceptions import (
    DatabaseConnectionError,
    DatabaseError,
    DuplicateRecordError,
    mask_mongodb_uri,
)
from ghost_ai.db.models import (
    AuditLogDocument,
    AutomationLogDocument,
    ConversationDocument,
    MemoryDocument,
    ScreenshotDocument,
    TaskDocument,
    VisionAnalysisDocument,
)
from ghost_ai.db.repositories import (
    AuditLogRepository,
    AutomationLogRepository,
    ConversationRepository,
    GhostRepositories,
    MemoryRepository,
    ScreenshotRepository,
    TaskRepository,
    VisionAnalysisRepository,
)

__all__ = [
    "AuditLogDocument",
    "AuditLogRepository",
    "AutomationLogDocument",
    "AutomationLogRepository",
    "ConversationDocument",
    "ConversationRepository",
    "DatabaseConnectionError",
    "DatabaseError",
    "DuplicateRecordError",
    "GhostRepositories",
    "MemoryDocument",
    "MemoryRepository",
    "MongoDBManager",
    "ScreenshotDocument",
    "ScreenshotRepository",
    "TaskDocument",
    "TaskRepository",
    "VisionAnalysisDocument",
    "VisionAnalysisRepository",
    "mask_mongodb_uri",
]
