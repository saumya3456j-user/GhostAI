"""CLI and backend entrypoint for Ghost AI."""

import argparse
import sys

import uvicorn

from ghost_ai.config.settings import get_settings
from ghost_ai.db.exceptions import mask_mongodb_uri


def run(argv: list[str] | None = None) -> int:
    """Run environment check or start the local Ghost AI backend."""
    parser = argparse.ArgumentParser(prog="ghost-ai", description="Ghost AI desktop assistant backend")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and print non-secret runtime info without starting the server.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.check:
        print(
            f"Ghost AI config OK | Python {sys.version.split()[0]} | "
            f"bind={settings.ghost_host}:{settings.ghost_port} | "
            f"providers={settings.provider_priority} | "
            f"ollama_model={settings.ghost_ollama_model} | "
            f"mongodb={mask_mongodb_uri(settings.mongodb_uri)}/{settings.mongodb_database}"
        )
        return 0

    uvicorn.run(
        "ghost_ai.api.app:create_app",
        factory=True,
        host=settings.ghost_host,
        port=settings.ghost_port,
        reload=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
