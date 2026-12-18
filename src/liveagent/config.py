"""Validated configuration and logging setup for LiveAgent."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_ENV_FIELD_MAP: dict[str, str] = {
    "LIVEAGENT_LOG_LEVEL": "log_level",
    "LIVEAGENT_DRY_RUN": "dry_run",
    "LIVEAGENT_REQUIRE_CONFIRMATION": "require_confirmation",
    "LIVEAGENT_LOCAL_ONLY": "local_only",
    "LIVEAGENT_OLLAMA_BASE_URL": "ollama_base_url",
    "LIVEAGENT_OLLAMA_MODEL": "ollama_model",
    "LIVEAGENT_OLLAMA_KEEP_ALIVE": "ollama_keep_alive",
    "LIVEAGENT_OLLAMA_NUM_CTX": "ollama_num_ctx",
    "LIVEAGENT_OLLAMA_TIMEOUT_SECONDS": "ollama_timeout_seconds",
    "LIVEAGENT_MAX_SCREENSHOT_DIMENSION": "max_screenshot_dimension",
    "LIVEAGENT_ACTION_TIMEOUT_SECONDS": "action_timeout_seconds",
    "LIVEAGENT_EMERGENCY_STOP_HOTKEY": "emergency_stop_hotkey",
    "LIVEAGENT_STRUCTURED_CONTROLS_ENABLED": "structured_controls_enabled",
    "LIVEAGENT_BROWSER_CDP_URL": "browser_cdp_url",
    "LIVEAGENT_BROWSER_CHANNEL": "browser_channel",
    "LIVEAGENT_UIA_BACKEND": "uia_backend",
    "LIVEAGENT_UIA_MAX_ELEMENTS": "uia_max_elements",
    "LIVEAGENT_CLOUD_ESCALATION_ENABLED": "cloud_escalation_enabled",
    "LIVEAGENT_GEMINI_MODEL": "gemini_model",
    "LIVEAGENT_GEMINI_HEAVY_MODEL": "gemini_heavy_model",
    "LIVEAGENT_GEMINI_TIMEOUT_SECONDS": "gemini_timeout_seconds",
    "LIVEAGENT_GEMINI_MAX_RETRIES": "gemini_max_retries",
    "LIVEAGENT_GEMINI_THINKING_LEVEL": "gemini_thinking_level",
    "LIVEAGENT_GEMINI_DAILY_LIMIT": "gemini_daily_limit",
    "LIVEAGENT_GEMINI_MAX_IMAGE_DIMENSION": "gemini_max_image_dimension",
    "LIVEAGENT_DECISION_ROUTER_ENABLED": "decision_router_enabled",
    "LIVEAGENT_DECISION_ROUTER_MODEL": "decision_router_model",
    "LIVEAGENT_DECISION_ROUTER_CONFIDENCE_THRESHOLD": "decision_router_confidence_threshold",
    "LIVEAGENT_DECISION_ROUTER_TIMEOUT_SECONDS": "decision_router_timeout_seconds",
}


class AppSettings(BaseModel):
    """Immutable runtime settings for Layer 1 offline execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    log_level: LogLevel = "INFO"
    dry_run: bool = True
    require_confirmation: bool = True
    local_only: bool = True

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3-vl:2b-instruct"
    ollama_keep_alive: str = "5m"
    ollama_num_ctx: int = Field(default=4096, ge=512, le=32768)
    ollama_timeout_seconds: float = Field(default=60.0, gt=0.0, le=300.0)

    max_screenshot_dimension: int = Field(default=1024, ge=320, le=3840)
    action_timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    emergency_stop_hotkey: str = "ctrl+alt+backspace"

    structured_controls_enabled: bool = True
    browser_cdp_url: str | None = None
    browser_channel: Literal["chrome", "msedge", "chromium"] = "chrome"
    uia_backend: Literal["uia", "win32"] = "uia"
    uia_max_elements: int = Field(default=100, ge=10, le=500)

    cloud_escalation_enabled: bool = False
    gemini_model: str = "gemini-3-flash-preview"
    gemini_heavy_model: str = "gemini-4-hydrogen"
    gemini_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    gemini_max_retries: int = Field(default=1, ge=0, le=3)
    gemini_thinking_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    gemini_daily_limit: int = Field(default=20, ge=1, le=1000)
    gemini_max_image_dimension: int = Field(default=768, ge=256, le=1280)

    decision_router_enabled: bool = False
    decision_router_model: str = "d1-omni"
    decision_router_confidence_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    decision_router_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)

    @field_validator("browser_cdp_url")
    @classmethod
    def _validate_cdp_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().rstrip("/")
        if not cleaned:
            return None
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https", "ws", "wss"} or not parsed.hostname:
            raise ValueError("browser_cdp_url must be a valid HTTP/WS URL with a host")
        return cleaned

    @field_validator("ollama_base_url")
    @classmethod
    def _validate_ollama_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("ollama_base_url must be a valid HTTP/HTTPS URL with a host")
        return cleaned

    @field_validator(
        "ollama_model",
        "ollama_keep_alive",
        "emergency_stop_hotkey",
        "gemini_model",
        "gemini_heavy_model",
        "decision_router_model",
    )
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Setting value must not be empty")
        return cleaned

    @field_validator("gemini_thinking_level", mode="before")
    @classmethod
    def _normalize_thinking_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @model_validator(mode="after")
    def _enforce_local_only_endpoint(self) -> AppSettings:
        if self.local_only:
            hostname = urlparse(self.ollama_base_url).hostname
            if hostname not in _LOCAL_HOSTS:
                raise ValueError(
                    "local_only=True requires ollama_base_url to target localhost/loopback"
                )
            if self.browser_cdp_url is not None:
                cdp_host = urlparse(self.browser_cdp_url).hostname
                if cdp_host not in _LOCAL_HOSTS:
                    raise ValueError(
                        "local_only=True requires browser_cdp_url to target localhost/loopback"
                    )
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> AppSettings:
        """Build validated settings from LIVEAGENT_* environment variables."""
        source = os.environ if environ is None else environ
        overrides: dict[str, Any] = {}
        for env_key, field_name in _ENV_FIELD_MAP.items():
            raw_value = source.get(env_key)
            if raw_value is not None and raw_value.strip() != "":
                overrides[field_name] = raw_value.strip()
        return cls(**overrides)


def configure_logging(level: LogLevel = "INFO") -> logging.Logger:
    """Configure and return the root package logger without duplicating handlers."""
    logger = logging.getLogger("liveagent")
    logger.setLevel(getattr(logging, level))

    if not any(h.get_name() == "liveagent_stream" for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.set_name("liveagent_stream")
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
    return logger
