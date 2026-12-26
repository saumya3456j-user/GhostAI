"""Shared filesystem sandbox helpers enforcing allowed roots and blocking escapes."""

import os
from pathlib import Path, PureWindowsPath


def is_blocked_secret_file(path: Path) -> bool:
    """Return True if path points to a protected secret environment file."""
    name = path.name.lower()
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def _validate_raw_path(raw_path: str) -> None:
    cleaned = raw_path.strip()
    if not cleaned:
        raise PermissionError("Access denied: path cannot be empty.")
    if "\x00" in cleaned:
        raise PermissionError("Access denied: path contains invalid null byte.")
    if cleaned.startswith(("\\\\", "//")):
        raise PermissionError(f"Access denied: UNC or device paths are blocked ('{raw_path}').")
    win_drive = PureWindowsPath(cleaned).drive
    if win_drive.startswith(("\\\\", "//")):
        raise PermissionError(f"Access denied: UNC paths are blocked ('{raw_path}').")
    candidate = Path(cleaned)
    if win_drive and not candidate.is_absolute():
        raise PermissionError(
            f"Access denied: drive-relative paths are not allowed ('{raw_path}')."
        )


def _resolves_inside(path: Path, resolved_roots: list[Path]) -> Path | None:
    try:
        real = Path(os.path.realpath(path, strict=False))
    except OSError:
        return None
    for root in resolved_roots:
        if real.is_relative_to(root):
            return root
    return None


def _check_reparse_components(candidate: Path, resolved_roots: list[Path]) -> None:
    """Reject any symlink or Windows NTFS junction along the path that exits allowed roots."""
    norm = Path(os.path.abspath(candidate))
    matched_root: Path | None = None
    for root in resolved_roots:
        if norm.is_relative_to(root):
            matched_root = root
            break
    if matched_root is None:
        return

    rel_parts = norm.relative_to(matched_root).parts
    cursor = matched_root
    for part in rel_parts:
        cursor = cursor / part
        is_reparse = cursor.is_symlink() or (
            hasattr(cursor, "is_junction") and cursor.is_junction()
        )
        if is_reparse and _resolves_inside(cursor, resolved_roots) is None:
            raise PermissionError(
                f"Access denied: symlink or junction escapes approved directories ('{candidate}')."
            )


def is_path_within_roots(path: Path, allowed_roots: list[Path]) -> bool:
    """Return True if path (resolving symlinks and NTFS junctions) stays inside allowed_roots."""
    resolved_roots = [Path(os.path.realpath(root, strict=False)) for root in allowed_roots]
    if not resolved_roots:
        return False
    try:
        _check_reparse_components(path, resolved_roots)
    except PermissionError:
        return False
    return _resolves_inside(path, resolved_roots) is not None


def resolve_safe_path(raw_path: str, allowed_roots: list[Path]) -> Path:
    """Validate and resolve a user/tool path strictly within allowed_roots."""
    if not allowed_roots:
        raise PermissionError("No approved directories are configured.")

    _validate_raw_path(raw_path)
    resolved_roots = [Path(os.path.realpath(root, strict=False)) for root in allowed_roots]

    candidate = Path(raw_path.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = resolved_roots[0] / candidate

    _check_reparse_components(candidate, resolved_roots)
    resolved = Path(os.path.realpath(candidate, strict=False))

    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        raise PermissionError(
            f"Access denied: '{raw_path}' resolves outside approved directories."
        )
    if is_blocked_secret_file(resolved):
        raise PermissionError(
            f"Access denied: '{resolved.name}' is protected and cannot be read."
        )
    return resolved


def resolve_safe_output_path(
    raw_filename: str,
    target_dir: Path,
    allowed_roots: list[Path],
) -> Path:
    """Resolve an output filename strictly inside target_dir and allowed_roots."""
    cleaned = raw_filename.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or cleaned in (".", "..")
        or "/" in cleaned
        or "\\" in cleaned
        or PureWindowsPath(cleaned).drive
    ):
        raise PermissionError(f"Invalid or unsafe output filename '{raw_filename}'.")

    resolved_roots = [Path(os.path.realpath(root, strict=False)) for root in allowed_roots]
    raw_dir = target_dir.expanduser()
    _check_reparse_components(raw_dir, resolved_roots)
    resolved_dir = Path(os.path.realpath(raw_dir, strict=False))
    if not any(resolved_dir.is_relative_to(root) for root in resolved_roots):
        raise PermissionError(
            f"Output directory '{resolved_dir}' is outside approved roots."
        )
    resolved_dir.mkdir(parents=True, exist_ok=True)

    candidate = resolved_dir / cleaned
    _check_reparse_components(candidate, [resolved_dir])
    resolved = Path(os.path.realpath(candidate, strict=False))
    if not resolved.is_relative_to(resolved_dir):
        raise PermissionError(f"Path traversal blocked for '{raw_filename}'.")
    if is_blocked_secret_file(resolved):
        raise PermissionError(f"Access denied: '{resolved.name}' is protected.")
    return resolved
