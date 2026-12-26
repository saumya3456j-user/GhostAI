"""Idempotent SQLite-to-MongoDB migration and verification utility for Ghost AI."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import aiosqlite
from pydantic import BaseModel, Field

from ghost_ai.config.settings import Settings, get_settings
from ghost_ai.db.connection import MongoDBManager
from ghost_ai.db.models import (
    AuditLogDocument,
    ConversationDocument,
    TaskDocument,
    ensure_utc,
    sanitize_payload,
)
from ghost_ai.db.repositories import GhostRepositories
from ghost_ai.providers.base import ChatMessage


class FailedMigrationRecord(BaseModel):
    """Details about an individual SQLite row that failed to migrate."""

    table: str
    source_id: str
    error: str


class MigrationReport(BaseModel):
    """Summary and verification report produced by the SQLite-to-MongoDB migrator."""

    sqlite_path: str
    sqlite_exists: bool
    mongodb_database: str
    sqlite_counts: dict[str, int] = Field(default_factory=dict)
    inserted_counts: dict[str, int] = Field(default_factory=dict)
    skipped_existing_counts: dict[str, int] = Field(default_factory=dict)
    failed_records: list[FailedMigrationRecord] = Field(default_factory=list)
    verified: bool = False
    verification_details: dict[str, Any] = Field(default_factory=dict)
    rollback_instructions: str = (
        "The original SQLite database was opened read-only and never modified or deleted. "
        "To roll back, stop Ghost AI, restore GHOST_SQLITE_PATH in your backup/config, "
        "or drop the migrated MongoDB collections (`db.dropDatabase()`) before rerunning."
    )


async def _sqlite_tables(db: aiosqlite.Connection) -> set[str]:
    async with db.execute(
        "SELECT name FROM sqlite_master WHERE type='table';"
    ) as cursor:
        rows = await cursor.fetchall()
        return {str(row[0]) for row in rows}


async def migrate_sqlite_to_mongodb(
    sqlite_path: Path,
    repositories: GhostRepositories,
) -> MigrationReport:
    """Migrate records from an existing SQLite database into MongoDB without deleting SQLite."""
    report = MigrationReport(
        sqlite_path=str(sqlite_path),
        sqlite_exists=sqlite_path.exists(),
        mongodb_database=repositories.manager.database_name,
        sqlite_counts={"tasks": 0, "audit_logs": 0},
        inserted_counts={"tasks": 0, "conversations": 0, "audit_logs": 0},
        skipped_existing_counts={"tasks": 0, "conversations": 0, "audit_logs": 0},
    )

    if not sqlite_path.exists():
        report.verified = True
        report.verification_details = {"note": "No SQLite database file present; nothing to migrate."}
        return report

    await repositories.initialize()

    migrated_task_ids: list[str] = []
    migrated_log_ids: list[str] = []
    expected_task_fields: dict[str, tuple[str, str]] = {}

    # Open SQLite strictly read-only so source data is never altered.
    ro_uri = f"{sqlite_path.resolve().as_uri()}?mode=ro"
    async with aiosqlite.connect(ro_uri, uri=True) as sqlite_db:
        sqlite_db.row_factory = aiosqlite.Row
        tables = await _sqlite_tables(sqlite_db)

        if "tasks" in tables:
            async with sqlite_db.execute("SELECT * FROM tasks ORDER BY created_at ASC;") as cursor:
                task_rows = await cursor.fetchall()
            report.sqlite_counts["tasks"] = len(task_rows)

            for row in task_rows:
                task_id = str(row["task_id"])
                try:
                    planned_steps = json.loads(row["planned_steps_json"])
                    tool_calls = json.loads(row["tool_calls_json"])
                    messages = [
                        ChatMessage.model_validate(item)
                        for item in json.loads(row["messages_json"])
                    ]
                    created_at = ensure_utc(row["created_at"])
                    updated_at = ensure_utc(row["updated_at"])
                    completed_at = (
                        ensure_utc(row["completed_at"]) if row["completed_at"] else None
                    )
                    conv_id = f"conv-{task_id}" if messages else None

                    task_doc = TaskDocument(
                        task_id=task_id,
                        user_request=str(row["user_request"]),
                        planned_steps=planned_steps,
                        tool_calls=tool_calls,
                        messages=messages,
                        status=row["status"],
                        progress=str(row["progress_message"]),
                        final_result=row["final_result"],
                        error_message=row["error_message"],
                        provider=row["provider_used"],
                        model=row["model_used"],
                        conversation_id=conv_id,
                        created_at=created_at,
                        updated_at=updated_at,
                        completed_at=completed_at,
                    )
                    _, inserted = await repositories.tasks.upsert_one(task_doc)
                    if inserted:
                        report.inserted_counts["tasks"] += 1
                    else:
                        report.skipped_existing_counts["tasks"] += 1

                    migrated_task_ids.append(task_id)
                    expected_task_fields[task_id] = (
                        task_doc.user_request,
                        task_doc.status,
                    )

                    if conv_id is not None and messages:
                        conv_doc = ConversationDocument(
                            conversation_id=conv_id,
                            messages=messages,
                            task_ids=[task_id],
                            created_at=created_at,
                            updated_at=updated_at,
                        )
                        _, conv_inserted = await repositories.conversations.upsert_one(conv_doc)
                        if conv_inserted:
                            report.inserted_counts["conversations"] += 1
                        else:
                            report.skipped_existing_counts["conversations"] += 1
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    report.failed_records.append(
                        FailedMigrationRecord(
                            table="tasks",
                            source_id=task_id,
                            error=str(exc),
                        )
                    )

        if "audit_logs" in tables:
            async with sqlite_db.execute("SELECT * FROM audit_logs ORDER BY id ASC;") as cursor:
                audit_rows = await cursor.fetchall()
            report.sqlite_counts["audit_logs"] = len(audit_rows)

            for row in audit_rows:
                row_id = str(row["id"])
                log_id = f"sqlite-audit-{row_id}"
                try:
                    raw_args = json.loads(row["arguments_json"])
                    status_val = row["status"]
                    summary = str(row["output_summary"])
                    audit_doc = AuditLogDocument(
                        log_id=log_id,
                        task_id=str(row["task_id"]),
                        tool_name=str(row["tool_name"]),
                        redacted_arguments=sanitize_payload(raw_args),
                        execution_status=status_val,
                        error_info=summary if status_val != "success" else None,
                        output_summary=summary,
                        duration_ms=int(row["duration_ms"]),
                        timestamp=ensure_utc(row["created_at"]),
                    )
                    _, inserted = await repositories.audit_logs.upsert_one(audit_doc)
                    if inserted:
                        report.inserted_counts["audit_logs"] += 1
                    else:
                        report.skipped_existing_counts["audit_logs"] += 1
                    migrated_log_ids.append(log_id)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    report.failed_records.append(
                        FailedMigrationRecord(
                            table="audit_logs",
                            source_id=row_id,
                            error=str(exc),
                        )
                    )

    # Verification pass: verify counts and key fields in MongoDB
    mongo_tasks_total = await repositories.tasks.count()
    mongo_audit_total = await repositories.audit_logs.count()
    field_mismatches: list[str] = []

    for task_id, (expected_req, expected_status) in expected_task_fields.items():
        loaded = await repositories.tasks.get_by_id(task_id)
        if loaded is None:
            field_mismatches.append(f"Missing task '{task_id}' in MongoDB")
        elif loaded.user_request != expected_req or loaded.status != expected_status:
            field_mismatches.append(f"Field mismatch for task '{task_id}'")

    missing_logs = 0
    for log_id in migrated_log_ids:
        if await repositories.audit_logs.get_by_id(log_id) is None:
            missing_logs += 1

    counts_match = (
        len(migrated_task_ids) == report.sqlite_counts["tasks"]
        and len(migrated_log_ids) == report.sqlite_counts["audit_logs"]
        and mongo_tasks_total >= report.sqlite_counts["tasks"]
        and mongo_audit_total >= report.sqlite_counts["audit_logs"]
    )
    report.verified = (
        len(report.failed_records) == 0
        and len(field_mismatches) == 0
        and missing_logs == 0
        and counts_match
    )
    report.verification_details = {
        "mongodb_tasks_count": mongo_tasks_total,
        "mongodb_audit_logs_count": mongo_audit_total,
        "mongodb_conversations_count": await repositories.conversations.count(),
        "field_mismatches": field_mismatches,
        "missing_audit_logs": missing_logs,
    }
    return report


async def _run_cli(sqlite_path: Path | None, settings: Settings) -> int:
    source = sqlite_path or settings.ghost_sqlite_path
    manager = MongoDBManager(settings)
    repos = GhostRepositories(manager)
    try:
        report = await migrate_sqlite_to_mongodb(source, repos)
        print(report.model_dump_json(indent=2))
        return 0 if report.verified else 1
    finally:
        await repos.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for migrating legacy Ghost AI SQLite data to MongoDB."""
    parser = argparse.ArgumentParser(
        prog="ghost-ai-migrate",
        description="Migrate Ghost AI SQLite records into MongoDB safely.",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=None,
        help="Path to the source SQLite database (defaults to GHOST_SQLITE_PATH).",
    )
    args = parser.parse_args(argv)
    settings = get_settings()
    return asyncio.run(_run_cli(args.sqlite_path, settings))


if __name__ == "__main__":
    raise SystemExit(main())
