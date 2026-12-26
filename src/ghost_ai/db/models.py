"""Canonical Pydantic document schemas for all six Ghost AI MongoDB collections."""

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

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

AuditStatus = Literal["success", "error", "denied", "timeout", "confirmation_required"]
PermissionRisk = Literal["low", "medium", "high"]


def utc_now() -> datetime:
    """Return a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def ensure_utc(value: datetime | str) -> datetime:
    """Normalize an ISO string or naive/aware datetime into a UTC-aware datetime."""
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def to_utc_iso(value: datetime | str | None) -> str | None:
    """Convert a datetime or ISO string to a normalized UTC ISO-8601 string."""
    if value is None:
        return None
    return ensure_utc(value).isoformat()


def sanitize_payload(value: Any) -> Any:
    """Recursively redact secret patterns inside dicts/lists before database storage."""
    if isinstance(value, str):
        return sanitize_error_message(value)
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for k, v in value.items():
            lowered = str(k).lower()
            if any(tok in lowered for tok in ("api_key", "password", "secret", "token")) and v:
                redacted[k] = "[REDACTED]"
            else:
                redacted[k] = sanitize_payload(v)
        return redacted
    if isinstance(value, list):
        return [sanitize_payload(item) for item in value]
    return value


class TaskDocument(BaseModel):
    """MongoDB document schema for the `tasks` collection."""

    task_id: str
    user_request: str
    planned_steps: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    messages: list[ChatMessage] = Field(default_factory=list)
    status: TaskStatus = "pending"
    progress: str = "Queued"
    final_result: str | None = None
    error_message: str | None = None
    provider: str | None = None
    model: str | None = None
    conversation_id: str | None = None
    pending_confirmation: dict[str, Any] | None = None
    tainted: bool = False
    has_local_sensitive_data: bool = False
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None


class ConversationDocument(BaseModel):
    """MongoDB document schema for the `conversations` collection."""

    conversation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    messages: list[ChatMessage] = Field(default_factory=list)
    task_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MemoryDocument(BaseModel):
    """MongoDB document schema for the `memories` collection."""

    memory_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class AuditLogDocument(BaseModel):
    """MongoDB document schema for the `audit_logs` collection."""

    log_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    task_id: str
    tool_name: str
    redacted_arguments: dict[str, Any] = Field(default_factory=dict)
    execution_status: AuditStatus
    error_info: str | None = None
    output_summary: str = ""
    duration_ms: int = 0
    timestamp: datetime = Field(default_factory=utc_now)


class AutomationLogDocument(BaseModel):
    """MongoDB document schema for the `automation_logs` collection."""

    automation_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    task_id: str = "automation"
    tool_name: str
    action_details: dict[str, Any] = Field(default_factory=dict)
    permission_level: PermissionRisk = "medium"
    execution_status: AuditStatus
    error_info: str | None = None
    duration_ms: int = 0
    timestamp: datetime = Field(default_factory=utc_now)


class ScreenshotDocument(BaseModel):
    """MongoDB document schema for the `screenshots` collection (files stay on disk)."""

    screenshot_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    file_path: str
    capture_source: Literal["browser", "desktop"]
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)


class VisionAnalysisDocument(BaseModel):
    """MongoDB document schema for structured screen OCR, elements, and analysis."""

    analysis_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    screenshot_id: str
    application: str = "Unknown"
    visible_text: list[str] = Field(default_factory=list)
    ocr_lines: list[dict[str, Any]] = Field(default_factory=list)
    ocr_language: str = "unknown"
    elements: list[dict[str, Any]] = Field(default_factory=list)
    analysis_summary: str = ""
    vlm_provider: str | None = None
    vlm_model: str | None = None
    timestamp: datetime = Field(default_factory=utc_now)
