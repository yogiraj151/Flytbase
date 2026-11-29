"""
Configuration loader for drone-agent.
Reads YAML config files and environment variables.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env if present
load_dotenv()

_BASE = Path(__file__).parent.parent.parent  # repo root


def _find_config(filename: str) -> Path:
    """Locate a config file by searching config/ relative to repo root."""
    candidates = [
        _BASE / "config" / filename,
        Path.cwd() / "config" / filename,
        Path.cwd() / filename,
    ]
    for p in candidates:
        if p.exists():
            return p
    # Return default path even if missing (will raise on load)
    return _BASE / "config" / filename


def load_yaml(filename: str) -> dict[str, Any]:
    """Load a YAML config file and return its contents as a dict."""
    path = _find_config(filename)
    if not path.exists():
        logger.warning("Config file not found: %s", path)
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_rules() -> dict[str, Any]:
    """Load alert rules configuration."""
    return load_yaml("rules.yaml")


def load_zones() -> dict[str, Any]:
    """Load zone configuration."""
    data = load_yaml("zones.yaml")
    return data.get("zones", {})


class AppConfig:
    """Central application configuration."""

    def __init__(self) -> None:
        self._rules: dict[str, Any] = load_rules()
        self._zones: dict[str, Any] = load_zones()

    # ── LLM settings ──────────────────────────────────────────────────────────
    @property
    def llm_provider(self) -> str | None:
        return os.getenv("LLM_PROVIDER", "").strip() or None

    @property
    def llm_api_key(self) -> str | None:
        return os.getenv("LLM_API_KEY", "").strip() or None

    @property
    def llm_model(self) -> str | None:
        return os.getenv("LLM_MODEL", "").strip() or None

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_provider and self.llm_api_key)

    # ── Embedding settings ─────────────────────────────────────────────────────
    @property
    def embed_model(self) -> str:
        return os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

    # ── Output settings ────────────────────────────────────────────────────────
    @property
    def output_dir(self) -> Path:
        d = Path(os.getenv("OUTPUT_DIR", "outputs"))
        try:
            d.mkdir(parents=True, exist_ok=True)
            return d
        except OSError:
            # Read-only filesystem (e.g., Vercel serverless): fall back to /tmp/outputs
            fallback = Path("/tmp/outputs")
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback

    @property
    def db_path(self) -> Path:
        return self.output_dir / "drone_agent.db"

    @property
    def events_log_path(self) -> Path:
        return self.output_dir / "events.log"

    @property
    def alerts_log_path(self) -> Path:
        return self.output_dir / "alerts.log"

    @property
    def log_level(self) -> str:
        return os.getenv("LOG_LEVEL", "INFO").upper()

    # ── Rules ─────────────────────────────────────────────────────────────────
    @property
    def night_start(self) -> int:
        return self._rules.get("night_hours", {}).get("start", 22)

    @property
    def night_end(self) -> int:
        return self._rules.get("night_hours", {}).get("end", 6)

    @property
    def loitering_frames(self) -> int:
        return self._rules.get("loitering", {}).get("consecutive_frames", 5)

    @property
    def loitering_minutes(self) -> int:
        return self._rules.get("loitering", {}).get("time_minutes", 3)

    @property
    def loitering_cooldown_minutes(self) -> int:
        return self._rules.get("loitering", {}).get("cooldown_minutes", 15)

    @property
    def repeat_visitor_min(self) -> int:
        return self._rules.get("repeat_visitor", {}).get("min_visits", 2)

    @property
    def low_altitude_m(self) -> float:
        return self._rules.get("drone_safety", {}).get("low_altitude_m", 5.0)

    @property
    def low_battery_pct(self) -> float:
        return self._rules.get("drone_safety", {}).get("low_battery_pct", 15.0)

    @property
    def gps_jump_meters(self) -> float:
        return self._rules.get("drone_safety", {}).get("gps_jump_meters", 500.0)

    @property
    def alert_cooldown_seconds(self) -> int:
        return self._rules.get("alert_cooldown_seconds", 60)

    @property
    def restricted_zone_severity(self) -> str:
        return self._rules.get("restricted_zone_severity", "HIGH")

    # ── Zones ─────────────────────────────────────────────────────────────────
    def is_restricted(self, zone: str) -> bool:
        """Check whether a zone is marked restricted."""
        return self._zones.get(zone, {}).get("restricted", False)

    def zone_display(self, zone: str) -> str:
        """Return human-friendly zone name."""
        return self._zones.get(zone, {}).get("display_name", zone.replace("_", " ").title())


# Singleton
_config: AppConfig | None = None


def get_config() -> AppConfig:
    """Return the singleton AppConfig instance."""
    global _config
    if _config is None:
        _config = AppConfig()
    return _config
