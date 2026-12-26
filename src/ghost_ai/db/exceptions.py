"""Database exceptions and URI masking helpers for Ghost AI MongoDB layer."""

import re

_URI_CRED_PATTERN = re.compile(r"(mongodb(?:\+srv)?://)([^:/@\s]+):([^@\s]+)@")


def mask_mongodb_uri(uri: str) -> str:
    """Mask username and password in a MongoDB connection URI before logging."""
    return _URI_CRED_PATTERN.sub(r"\1[REDACTED]:[REDACTED]@", uri)


class DatabaseError(Exception):
    """Base exception for Ghost AI database operations."""


class DatabaseConnectionError(DatabaseError):
    """Raised when MongoDB cannot be reached or fails health checks."""


class DuplicateRecordError(DatabaseError):
    """Raised when inserting a document with an existing unique identifier."""
