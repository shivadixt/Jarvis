"""Focused unit tests for Layer 1 configuration and logging."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from liveagent import __version__
from liveagent.config import AppSettings, configure_logging


def test_package_version_present() -> None:
    assert __version__ == "0.1.0"


def test_safe_defaults_are_enabled() -> None:
    settings = AppSettings()

    assert settings.dry_run is True
    assert settings.require_confirmation is True
    assert settings.local_only is True
    assert settings.ollama_model == "qwen3-vl:2b-instruct"
    assert settings.ollama_num_ctx == 4096
    assert settings.ollama_keep_alive == "5m"
    assert settings.ollama_base_url == "http://localhost:11434"


def test_from_env_applies_valid_overrides() -> None:
    env = {
        "LIVEAGENT_LOG_LEVEL": "debug",
        "LIVEAGENT_DRY_RUN": "false",
        "LIVEAGENT_OLLAMA_NUM_CTX": "8192",
        "LIVEAGENT_OLLAMA_TIMEOUT_SECONDS": "45.5",
        "LIVEAGENT_OLLAMA_BASE_URL": "http://127.0.0.1:11434/",
    }

    settings = AppSettings.from_env(env)

    assert settings.log_level == "DEBUG"
    assert settings.dry_run is False
    assert settings.ollama_num_ctx == 8192
    assert settings.ollama_timeout_seconds == 45.5
    assert settings.ollama_base_url == "http://127.0.0.1:11434"


def test_from_env_ignores_blank_values() -> None:
    settings = AppSettings.from_env({"LIVEAGENT_OLLAMA_MODEL": "   "})
    assert settings.ollama_model == "qwen3-vl:2b-instruct"


def test_local_only_rejects_remote_ollama_url() -> None:
    with pytest.raises(ValidationError, match="localhost/loopback"):
        AppSettings(local_only=True, ollama_base_url="https://example.com:11434")


def test_invalid_bounds_and_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        AppSettings(ollama_num_ctx=128)

    with pytest.raises(ValidationError):
        AppSettings(ollama_timeout_seconds=0)

    with pytest.raises(ValidationError):
        AppSettings(ollama_model="   ")

    with pytest.raises(ValidationError):
        AppSettings(unknown_setting="value")  # type: ignore[call-arg]


def test_configure_logging_does_not_duplicate_handlers() -> None:
    logger = configure_logging("DEBUG")
    initial_count = len(logger.handlers)
    stream_handlers = [h for h in logger.handlers if h.get_name() == "liveagent_stream"]

    logger_again = configure_logging("WARNING")
    stream_handlers_again = [
        h for h in logger_again.handlers if h.get_name() == "liveagent_stream"
    ]

    assert logger is logger_again
    assert len(stream_handlers) == 1
    assert len(stream_handlers_again) == 1
    assert len(logger_again.handlers) == initial_count
    assert logger_again.level == logging.WARNING
