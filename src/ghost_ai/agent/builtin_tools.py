"""Safe built-in tools with strict directory sandboxing for Ghost AI."""

import ctypes
import os
import platform
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field

from ghost_ai.agent.tools import RegisteredTool, ToolRegistry

_SKIP_SEARCH_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache"}


class _StrictArgsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetCurrentTimeArgs(_StrictArgsModel):
    """Input schema for get_current_time."""

    timezone_name: str = Field(
        default="local",
        description="Timezone name ('local', 'UTC', or an IANA zone like 'Asia/Kolkata').",
    )


class GetSystemInfoArgs(_StrictArgsModel):
    """Input schema for get_system_information."""


class ListDirectoryArgs(_StrictArgsModel):
    """Input schema for list_directory."""

    path: str = Field(
        default=".",
        description="Relative or absolute path inside an approved directory.",
    )
    max_entries: int = Field(default=100, ge=1, le=500)


class SearchFilesArgs(_StrictArgsModel):
    """Input schema for search_files."""

    pattern: str = Field(
        min_length=1,
        max_length=120,
        description="Glob pattern such as '*.py' or '*.md'.",
    )
    directory: str = Field(
        default=".",
        description="Approved directory to search recursively.",
    )
    max_results: int = Field(default=50, ge=1, le=200)


class ReadTextFileArgs(_StrictArgsModel):
    """Input schema for read_text_file."""

    path: str = Field(
        min_length=1,
        description="Path to a UTF-8 text file inside an approved directory.",
    )
    max_chars: int = Field(default=8000, ge=1, le=65536)


def _is_blocked_secret_file(path: Path) -> bool:
    name = path.name.lower()
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def _resolve_safe_path(raw_path: str, allowed_roots: list[Path]) -> Path:
    if not allowed_roots:
        raise PermissionError("No approved directories are configured.")

    resolved_roots = [root.resolve() for root in allowed_roots]
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = resolved_roots[0] / candidate
    resolved = candidate.resolve()

    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        raise PermissionError(
            f"Access denied: '{raw_path}' is outside approved directories."
        )
    if _is_blocked_secret_file(resolved):
        raise PermissionError(
            f"Access denied: '{resolved.name}' is protected and cannot be read."
        )
    return resolved


def _windows_ram_mb() -> int | None:
    if platform.system() != "Windows":
        return None

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return int(status.ullTotalPhys // (1024 * 1024))
    return None


def create_default_tool_registry(
    allowed_roots: list[Path],
    *,
    max_file_bytes: int = 65536,
) -> ToolRegistry:
    """Create a ToolRegistry populated with the five safe read-only Ghost AI tools."""
    resolved_roots = [root.resolve() for root in allowed_roots]

    def get_current_time(args: GetCurrentTimeArgs) -> dict[str, Any]:
        tz_name = args.timezone_name.strip()
        if tz_name.lower() == "local":
            now = datetime.now().astimezone()
            tz_label = str(now.tzinfo)
        elif tz_name.upper() == "UTC":
            now = datetime.now(UTC)
            tz_label = "UTC"
        else:
            try:
                now = datetime.now(ZoneInfo(tz_name))
            except ZoneInfoNotFoundError as exc:
                raise ValueError(f"Unknown timezone '{tz_name}'.") from exc
            tz_label = tz_name

        return {
            "iso": now.isoformat(),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
            "timezone": tz_label,
        }

    def get_system_information(_args: GetSystemInfoArgs) -> dict[str, Any]:
        disk = shutil.disk_usage(resolved_roots[0])
        info: dict[str, Any] = {
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "python_version": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "workspace_disk_free_gb": round(disk.free / (1024**3), 2),
            "workspace_disk_total_gb": round(disk.total / (1024**3), 2),
            "approved_roots": [str(r) for r in resolved_roots],
        }
        total_ram_mb = _windows_ram_mb()
        if total_ram_mb is not None:
            info["total_ram_mb"] = total_ram_mb
        return info

    def list_directory(args: ListDirectoryArgs) -> dict[str, Any]:
        target = _resolve_safe_path(args.path, resolved_roots)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: '{args.path}'.")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: '{args.path}'.")

        entries: list[dict[str, Any]] = []
        for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if _is_blocked_secret_file(entry):
                continue
            entries.append(
                {
                    "name": entry.name,
                    "type": "dir" if entry.is_dir() else "file",
                    "size_bytes": entry.stat().st_size if entry.is_file() else None,
                }
            )
            if len(entries) >= args.max_entries:
                break

        return {
            "directory": str(target),
            "count": len(entries),
            "entries": entries,
        }

    def search_files(args: SearchFilesArgs) -> dict[str, Any]:
        base_dir = _resolve_safe_path(args.directory, resolved_roots)
        if not base_dir.exists():
            raise FileNotFoundError(f"Directory does not exist: '{args.directory}'.")
        if not base_dir.is_dir():
            raise NotADirectoryError(f"Path is not a directory: '{args.directory}'.")

        matches: list[str] = []
        for match in base_dir.rglob(args.pattern):
            rel_parts = set(match.relative_to(base_dir).parts)
            if rel_parts & _SKIP_SEARCH_DIRS:
                continue
            if _is_blocked_secret_file(match):
                continue
            if match.is_file():
                matches.append(str(match.relative_to(base_dir)))
                if len(matches) >= args.max_results:
                    break

        return {
            "directory": str(base_dir),
            "pattern": args.pattern,
            "count": len(matches),
            "matches": matches,
        }

    def read_text_file(args: ReadTextFileArgs) -> dict[str, Any]:
        target = _resolve_safe_path(args.path, resolved_roots)
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: '{args.path}'.")
        if not target.is_file():
            raise IsADirectoryError(f"Path is not a file: '{args.path}'.")

        size_bytes = target.stat().st_size
        if size_bytes > max_file_bytes:
            raise ValueError(
                f"File '{target.name}' is {size_bytes} bytes, exceeding limit of {max_file_bytes} bytes."
            )

        try:
            content = target.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"File '{target.name}' is not valid UTF-8 text.") from exc

        truncated = len(content) > args.max_chars
        return {
            "path": str(target),
            "size_bytes": size_bytes,
            "truncated": truncated,
            "content": content[: args.max_chars],
        }

    registry = ToolRegistry()
    registry.register(
        RegisteredTool(
            name="get_current_time",
            description="Get the current date, time, weekday, and timezone.",
            args_model=GetCurrentTimeArgs,
            handler=get_current_time,
            requires_confirmation=False,
            risk_level="low",
        )
    )
    registry.register(
        RegisteredTool(
            name="get_system_information",
            description="Get safe non-secret local system details (OS, Python, CPU, RAM, disk).",
            args_model=GetSystemInfoArgs,
            handler=get_system_information,
            requires_confirmation=False,
            risk_level="low",
        )
    )
    registry.register(
        RegisteredTool(
            name="list_directory",
            description="List files and folders inside an approved workspace directory.",
            args_model=ListDirectoryArgs,
            handler=list_directory,
            requires_confirmation=False,
            risk_level="low",
        )
    )
    registry.register(
        RegisteredTool(
            name="search_files",
            description="Recursively search for files matching a glob pattern inside approved directories.",
            args_model=SearchFilesArgs,
            handler=search_files,
            requires_confirmation=False,
            risk_level="low",
        )
    )
    registry.register(
        RegisteredTool(
            name="read_text_file",
            description="Read a UTF-8 text file inside an approved directory.",
            args_model=ReadTextFileArgs,
            handler=read_text_file,
            requires_confirmation=False,
            risk_level="low",
        )
    )
    return registry
