"""Application settings loaded safely from environment variables or .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BLOCKED_EXECUTABLES = frozenset(
    {
        # Shells and terminals
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "wt",
        "wt.exe",
        "windowsterminal",
        "windowsterminal.exe",
        "conhost",
        "conhost.exe",
        "openconsole",
        "openconsole.exe",
        "bash",
        "bash.exe",
        "sh",
        "zsh",
        "fish",
        "wsl",
        "wsl.exe",
        "wslg",
        "mintty",
        "alacritty",
        "wezterm",
        "wezterm-gui",
        "kitty",
        "hyper",
        "tabby",
        "cmder",
        "putty",
        "ssh",
        # Script engines and admin tools
        "python",
        "python.exe",
        "python3",
        "pythonw",
        "py",
        "node",
        "deno",
        "bun",
        "cscript",
        "wscript",
        "mshta",
        "rundll32",
        "regsvr32",
        "msiexec",
        "regedit",
        "regedit.exe",
        "reg",
        "reg.exe",
        "taskkill",
        "taskkill.exe",
        "format",
        "schtasks",
        "sc",
        "netsh",
        "certutil",
        "bitsadmin",
        # Code editors and IDEs
        "code",
        "code.exe",
        "code-insiders",
        "codium",
        "cursor",
        "windsurf",
        "antigravity",
        "zed",
        "notepad++",
        "notepad++.exe",
        "sublime_text",
        "subl",
        "atom",
        "vim",
        "nvim",
        "gvim",
        "nano",
        "emacs",
        "pycharm",
        "pycharm64",
        "idea",
        "idea64",
        "webstorm",
        "goland",
        "clion",
        "rider",
        "devenv",
        "eclipse",
    }
)


class Settings(BaseSettings):
    """Typed runtime configuration for Ghost AI.

    Secrets such as API keys must be supplied via environment variables or a local
    ``.env`` file and are never hardcoded in source code.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    ghost_app_env: Literal["development", "production", "test"] = "development"
    ghost_log_level: str = "INFO"
    ghost_local_only_mode: bool = False

    # Local server (loopback-only by default for safety)
    ghost_host: str = "127.0.0.1"
    ghost_port: int = Field(default=8765, ge=1, le=65535)
    ghost_local_auth_token: SecretStr | None = None
    ghost_allowed_origins: str = "http://127.0.0.1,http://localhost,http://[::1],app://ghost-ai"

    # Primary online provider: Groq
    groq_api_key: SecretStr | None = None
    ghost_groq_model: str = "openai/gpt-oss-120b"
    ghost_groq_max_completion_tokens: int = Field(default=4096, ge=256, le=65536)
    ghost_groq_reasoning_effort: Literal["low", "medium", "high"] | None = "low"

    # Secondary online provider: Google Gemini
    gemini_api_key: SecretStr | None = None
    ghost_gemini_model: str = "gemini-4-hydrogen"

    # Offline fallback provider: Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ghost_ollama_model: str = "qwen3.5:4b"
    ghost_ollama_num_ctx: int = Field(default=4096, ge=512)
    ghost_ollama_keep_alive: str = "5m"
    ghost_ollama_think: bool = False

    # Failover & circuit breaker
    ghost_provider_order: str = "groq,gemini,ollama"
    ghost_request_timeout_seconds: float = Field(default=60.0, gt=0)
    ghost_circuit_cooldown_seconds: float = Field(default=60.0, ge=0)

    # Persistence (MongoDB primary; ghost_sqlite_path kept for migration) & logging
    ghost_data_dir: Path = Path("./data")
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "ghost_ai"
    mongodb_connect_timeout_ms: int = Field(default=5000, ge=500)
    ghost_sqlite_path: Path = Path("./data/ghost_ai.db")
    ghost_log_dir: Path = Path("./logs")

    # Agent Engine & tool safety
    ghost_allowed_roots: str = "."
    ghost_agent_max_iterations: int = Field(default=10, ge=1, le=50)
    ghost_agent_max_model_calls: int = Field(default=20, ge=1, le=100)
    ghost_agent_max_task_seconds: float = Field(default=120.0, gt=0)
    ghost_agent_tool_timeout_seconds: float = Field(default=10.0, gt=0)
    ghost_agent_max_file_bytes: int = Field(default=65536, ge=1024)

    # Computer automation (browser + Windows desktop)
    ghost_automation_enabled: bool = True
    ghost_browser_headless: bool = True
    ghost_browser_channel: str | None = None
    ghost_automation_timeout_seconds: float = Field(default=20.0, gt=0)
    ghost_automation_dir: Path = Path("./data/automation")
    ghost_approved_apps: str = "notepad,calc,mspaint,msedge,chrome,explorer"
    ghost_automation_require_medium_confirmation: bool = False

    # Visual Intelligence (read-only screen capture, OCR, detection & VLM gating)
    ghost_vision_enabled: bool = True
    ghost_ocr_enabled: bool = True
    ghost_ocr_engine: Literal["rapidocr"] = "rapidocr"
    ghost_vision_max_image_mb: float = Field(default=10.0, gt=0, le=50.0)
    ghost_vision_allow_cloud: bool = False
    ghost_allow_cloud_for_local_data: bool = False
    ghost_vision_screenshot_dir: Path = Path("./data/automation/screenshots")

    @property
    def provider_priority(self) -> list[str]:
        """Return ordered provider identifiers from configuration."""
        return [p.strip().lower() for p in self.ghost_provider_order.split(",") if p.strip()]

    @property
    def allowed_roots(self) -> list[Path]:
        """Return resolved directory paths approved for safe file tools."""
        roots: list[Path] = []
        for raw in self.ghost_allowed_roots.split(","):
            item = raw.strip()
            if item:
                roots.append(Path(item).expanduser().resolve())
        return roots or [Path.cwd().resolve()]

    @property
    def approved_apps(self) -> list[str]:
        """Return normalized approved application names excluding blocked shells/editors."""
        apps: list[str] = []
        for raw in self.ghost_approved_apps.split(","):
            app = raw.strip().lower()
            if not app:
                continue
            stem = Path(app).stem
            if app in BLOCKED_EXECUTABLES or stem in BLOCKED_EXECUTABLES:
                continue
            apps.append(app)
        return apps

    @property
    def allowed_origins(self) -> list[str]:
        """Return configured non-wildcard origins allowed to call the local API."""
        origins: list[str] = []
        for raw in self.ghost_allowed_origins.split(","):
            origin = raw.strip().rstrip("/")
            if origin and origin != "*":
                origins.append(origin)
        return origins


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
