"""Configuration management for Ghost AI."""

from ghost_ai.config.logging_config import configure_logging
from ghost_ai.config.settings import Settings, get_settings

__all__ = ["Settings", "configure_logging", "get_settings"]
