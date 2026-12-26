"""Application logging setup with secret redaction for Ghost AI."""

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

from ghost_ai.config.settings import Settings

_MONGO_CREDS_RE = re.compile(r"(mongodb(?:\+srv)?://)([^:/@\s]+):([^@\s]+)@")


class SecretRedactingFilter(logging.Filter):
    """Masks configured secret values before log records are formatted."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = [secret for secret in secrets if secret]

    def _redact(self, text: str) -> str:
        redacted = _MONGO_CREDS_RE.sub(r"\1[REDACTED]:[REDACTED]@", text)
        for secret in self._secrets:
            redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self._redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self._redact(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
        return True


def configure_logging(settings: Settings, log_dir: Path | None = None) -> logging.Logger:
    """Configure the ``ghost_ai`` logger with console and rotating file handlers."""
    target_dir = log_dir or settings.ghost_log_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "ghost_ai.log"

    secrets = [
        secret.get_secret_value()
        for secret in (
            settings.groq_api_key,
            settings.gemini_api_key,
            settings.ghost_local_auth_token,
        )
        if secret is not None
    ]
    secret_filter = SecretRedactingFilter(secrets)

    logger = logging.getLogger("ghost_ai")
    level = getattr(logging, settings.ghost_log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # Close and replace existing handlers so repeated app factory calls stay idempotent.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=1_048_576,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(secret_filter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(secret_filter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
