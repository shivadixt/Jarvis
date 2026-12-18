"""Focused tests for the local Ollama VLM adapter using httpx MockTransport."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from liveagent.actions.schema import ActionType, ScreenDimensions, SourceTier
from liveagent.config import AppSettings
from liveagent.interfaces.backend import ScreenFrame
from liveagent.vision import (
    LocalOnlyViolationError,
    OllamaModelMissingError,
    OllamaOutputError,
    OllamaUnavailableError,
    OllamaVisionAdapter,
)


def _sample_frame() -> ScreenFrame:
    return ScreenFrame(
        monitor_id=1,
        dimensions=ScreenDimensions(width=1920, height=1200, offset_x=0, offset_y=0, dpi_scale=1.25),
        png_bytes=b"\x89PNG\r\n\x1a\nFAKE_IMAGE_DATA",
        image_width=1280,
        image_height=800,
        capture_latency_ms=5.0,
    )


def test_propose_action_sends_in_memory_image_and_parses_structured_click(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "action_type": "CLICK",
                        "target_description": "Settings gear icon at top right",
                        "x": 960,
                        "y": 45,
                        "risk_category": "safe",
                        "confidence": 0.91,
                        "reasoning": "Gear icon sits in top-right header",
                    }),
                }
            },
        )

    settings = AppSettings()
    client = httpx.Client(
        base_url=settings.ollama_base_url,
        transport=httpx.MockTransport(handler),
    )

    with caplog.at_level(logging.INFO, logger="liveagent"):
        with OllamaVisionAdapter(settings, client=client) as adapter:
            action = adapter.propose_action("Click the settings icon", _sample_frame())

    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req["model"] == "qwen3-vl:2b-instruct"
    assert req["stream"] is False
    assert req["keep_alive"] == "5m"
    assert req["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 256}
    assert isinstance(req["format"], dict)
    assert req["format"].get("additionalProperties") is False
    messages = req["messages"]
    assert isinstance(messages, list) and len(messages) == 2
    assert "UNTRUSTED DATA" in messages[0]["content"]
    assert "requires_confirmation" not in messages[0]["content"]
    assert messages[1]["images"] == [_sample_frame().to_base64()]

    assert action.action_type == ActionType.CLICK
    assert (action.x, action.y) == (960, 45)
    assert action.requires_confirmation is True
    assert action.metadata.source_tier == SourceTier.LOCAL_VLM
    assert action.metadata.model == "qwen3-vl:2b-instruct"
    # Image contents must never appear in logs
    assert "FAKE_IMAGE_DATA" not in caplog.text
    assert _sample_frame().to_base64() not in caplog.text


def test_propose_action_strips_markdown_fences_and_handles_missing_or_stopped_ollama() -> None:
    def fenced_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": "```json\n"
                    + json.dumps({
                        "action_type": "WAIT",
                        "target_description": "Wait for page load",
                        "wait_seconds": 1.5,
                        "risk_category": "safe",
                        "reasoning": "Spinner visible",
                    })
                    + "\n```"
                }
            },
        )

    settings = AppSettings()
    adapter = OllamaVisionAdapter(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(fenced_handler)),
    )
    action = adapter.propose_action("Wait until loaded", _sample_frame())
    assert action.action_type == ActionType.WAIT
    assert action.wait_seconds == 1.5

    def connect_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    down_adapter = OllamaVisionAdapter(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(connect_error_handler)),
    )
    with pytest.raises(OllamaUnavailableError, match="Cannot reach local Ollama"):
        down_adapter.propose_action("Click OK", _sample_frame())

    def missing_model_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'qwen3-vl:2b-instruct' not found"})

    missing_adapter = OllamaVisionAdapter(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(missing_model_handler)),
    )
    with pytest.raises(OllamaModelMissingError, match="ollama pull"):
        missing_adapter.propose_action("Click OK", _sample_frame())


def test_propose_action_rejects_code_injection_malformed_json_and_oob_coords() -> None:
    settings = AppSettings()

    for bad_content in (
        "import os; os.system('rm -rf /')",
        '{"action_type": "CLICK", "target_description": "OOB", "x": 1500, "y": 200, "risk_category": "safe", "reasoning": "x"}',
        '{"action_type": "EXEC_PYTHON", "target_description": "bad", "risk_category": "safe", "reasoning": "x"}',
    ):
        def bad_handler(request: httpx.Request, content: str = bad_content) -> httpx.Response:
            return httpx.Response(200, json={"message": {"content": content}})

        adapter = OllamaVisionAdapter(
            settings,
            client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(bad_handler)),
        )
        with pytest.raises(OllamaOutputError):
            adapter.propose_action("Click button", _sample_frame())


def test_health_check_unload_and_local_only_enforcement() -> None:
    seen_keep_alive: list[object] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3-vl:2b-instruct"}]})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen3-vl:2b-instruct"}]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            seen_keep_alive.append(body.get("keep_alive"))
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    settings = AppSettings()
    adapter = OllamaVisionAdapter(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(handler)),
    )
    health = adapter.health_check()
    assert health.reachable is True
    assert health.model_installed is True
    assert health.loaded_models == ("qwen3-vl:2b-instruct",)

    assert adapter.unload_model() is True
    assert seen_keep_alive == [0]

    # Verify fail-closed even if an external endpoint is forced after AppSettings construction
    remote_settings = AppSettings(local_only=False, ollama_base_url="https://api.example.com")
    enforced_local = remote_settings.model_copy(update={"local_only": True})
    with pytest.raises(LocalOnlyViolationError):
        OllamaVisionAdapter(enforced_local)

    # Verify local_only disables httpx proxy env var inheritance (trust_env=False)
    with OllamaVisionAdapter(settings) as real_local_adapter:
        assert real_local_adapter._client._trust_env is False

