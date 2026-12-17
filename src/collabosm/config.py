"""Typed configuration and package resource path resolution for collabosm."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"
UPSTREAM_DIR = ASSETS_DIR / "upstream"
ICONS_DIR = ASSETS_DIR / "icon"
SHELL_HTML = ASSETS_DIR / "shell.html"
VM_DIR = PACKAGE_DIR / "vm"
BUNDLED_RECIPES = PACKAGE_DIR / "data" / "recipes.json"
DEFAULT_PROXY_TIMEOUT_S = 3600.0


def default_state_dir() -> Path:
    return Path(os.environ.get("COLLABOSM_STATE_DIR") or (Path.home() / ".collabosm"))


def resolve_recipes_path(explicit: str | Path | None = None) -> Path:
    """Resolve the active recipes registry: explicit path -> env -> bundled package data."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_path = os.environ.get("COLLABOSM_RECIPES") or os.environ.get("RECIPES_FILE")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return BUNDLED_RECIPES


class ServerSettings(BaseModel):
    """Runtime settings for the local Control Plane and OpenAI gateway."""

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=3020, ge=1, le=65535)
    ctx_default: int = Field(default=614224, ge=4096)
    proxy_timeout_s: float = Field(default=DEFAULT_PROXY_TIMEOUT_S, gt=0)
    session: str = Field(default="")
    on_start_failure: str = Field(default="preserve", pattern="^(preserve|release_created)$")
    transport: str = Field(default="ssh", pattern="^(ssh|cloudflare)$")
    public_tunnel: bool = False
    recover_stale_ssh: bool = False
    budget_cu: float = Field(default=200.0, gt=0)
    budget_start_balance_cu: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    idle_stop_min: int = Field(default=20, ge=1)
    keep_warm: bool = Field(default=False, strict=True)
    continuous: bool = Field(default=False, strict=True)
    max_session_h: float = Field(default=6.0, gt=0)
    state_dir: Path = Field(default_factory=default_state_dir)
    recipes_file: Path = Field(default_factory=resolve_recipes_path)
    external_endpoint: str | None = None
    external_key: str | None = None
    external_model: str | None = None
    open_browser: bool = True
    create_shortcut: bool = True

    @property
    def page_url(self) -> str:
        host = "127.0.0.1" if self.host in ("", "0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}/"
