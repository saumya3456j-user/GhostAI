"""Backend-only single-use expiring tool confirmation manager."""

import hashlib
import hmac
import json
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def hash_tool_arguments(arguments: dict[str, Any] | None) -> str:
    """Compute a deterministic SHA-256 digest of tool arguments."""
    canonical = json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ConfirmationToken:
    """Single-use, expiring approval bound to one task, tool name, and exact arguments."""

    approval_id: str
    task_id: str
    tool_name: str
    arguments_hash: str
    risk_level: str
    expires_at_monotonic: float
    used: bool = False


class ConfirmationManager:
    """Issues and validates backend-only tool execution approvals.

    Approvals are single-use, time-bounded, and cryptographically bound to
    the exact (task_id, tool_name, arguments) tuple. Never expose issuance to the LLM.
    """

    def __init__(
        self,
        *,
        default_ttl_seconds: float = 120.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._default_ttl_seconds = default_ttl_seconds
        self._clock = clock or time.monotonic
        self._tokens: dict[str, ConfirmationToken] = {}

    def issue_approval(
        self,
        task_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        risk_level: str = "high",
        ttl_seconds: float | None = None,
    ) -> ConfirmationToken:
        """Issue a backend approval token bound to exact tool and arguments."""
        ttl = self._default_ttl_seconds if ttl_seconds is None else ttl_seconds
        approval_id = secrets.token_urlsafe(24)
        token = ConfirmationToken(
            approval_id=approval_id,
            task_id=task_id,
            tool_name=tool_name,
            arguments_hash=hash_tool_arguments(arguments),
            risk_level=risk_level,
            expires_at_monotonic=self._clock() + max(0.0, ttl),
            used=False,
        )
        self._tokens[approval_id] = token
        return token

    def consume_approval(
        self,
        approval_id: str | None,
        *,
        task_id: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Validate and consume a single-use approval token. Returns (ok, reason)."""
        if not approval_id:
            return False, "Missing backend approval token."
        token = self._tokens.get(approval_id)
        if token is None:
            return False, "Unknown approval token."
        if token.used:
            return False, "Approval token has already been used."
        if self._clock() > token.expires_at_monotonic:
            token.used = True
            return False, "Approval token has expired."
        if token.task_id != task_id:
            return False, "Approval token does not match this task."
        if token.tool_name != tool_name:
            return False, f"Approval token was issued for '{token.tool_name}', not '{tool_name}'."

        actual_hash = hash_tool_arguments(arguments)
        if not hmac.compare_digest(token.arguments_hash, actual_hash):
            return False, "Approval token arguments do not match the requested tool arguments."

        token.used = True
        return True, "Approved"
