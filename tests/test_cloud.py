"""Focused tests for Layer 3 Gemini escalation, privacy guards, quotas, and fallback."""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    RiskCategory,
    ScreenDimensions,
    SourceTier,
)
from liveagent.cli import main as cli_main
from liveagent.cloud import (
    CloudPrivacyError,
    DailyQuotaTracker,
    EscalationPolicy,
    GeminiAuthError,
    GeminiCloudAdapter,
    GeminiOutputError,
    GeminiQuotaExceededError,
    GeminiRateLimitError,
    GeminiUnavailableError,
    map_computer_use_action,
    shrink_image_for_cloud,
)
from liveagent.config import AppSettings
from liveagent.core.agent import DesktopAgent
from liveagent.interfaces.backend import ScreenFrame
from liveagent.safety.kill_switch import KillSwitch


def _cloud_settings(**overrides: Any) -> AppSettings:
    defaults: dict[str, Any] = {
        "local_only": False,
        "cloud_escalation_enabled": True,
        "gemini_model": "gemini-3-flash-preview",
        "gemini_heavy_model": "gemini-4-hydrogen",
        "gemini_thinking_level": "LOW",
        "gemini_max_retries": 1,
        "gemini_daily_limit": 5,
    }
    defaults.update(overrides)
    return AppSettings(**defaults)


def _sample_frame(w: int = 1600, h: int = 1000) -> ScreenFrame:
    img = Image.new("RGB", (w, h), color=(30, 90, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = buf.getvalue()
    img.close()
    buf.close()
    return ScreenFrame(
        monitor_id=1,
        dimensions=ScreenDimensions(width=w, height=h),
        png_bytes=data,
        image_width=w,
        image_height=h,
        capture_latency_ms=4.0,
    )


class _FakeModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeGenaiClient:
    def __init__(self, handler: Any) -> None:
        self.models = _FakeModels(handler)


def test_escalation_policy_keeps_reflex_and_local_only_strictly_local() -> None:
    local_policy = EscalationPolicy(AppSettings(local_only=True, cloud_escalation_enabled=False))
    blocked = local_policy.evaluate("write an email to my professor")
    assert blocked.should_escalate is False
    assert blocked.blocked_by_privacy is True

    cloud_policy = EscalationPolicy(_cloud_settings())
    # Reflex shortcuts NEVER escalate
    for shortcut in ("open a new tab", "scroll down", "refresh page", "mute"):
        dec = cloud_policy.evaluate(shortcut)
        assert dec.should_escalate is False
        assert dec.reason == "reflex_local"

    # Complex writing escalates TEXT-ONLY (0 image tokens!)
    email_dec = cloud_policy.evaluate("write an email to my professor about tomorrow's lab")
    assert email_dec.should_escalate is True
    assert email_dec.reason == "complex_typing"
    assert email_dec.task_mode == "answer"
    assert email_dec.include_image is False

    # Visual Q&A escalates as single-image answer
    outfit_dec = cloud_policy.evaluate("verify if I am wearing a nice outfit")
    assert outfit_dec.should_escalate is True
    assert outfit_dec.reason == "visual_qa"
    assert outfit_dec.task_mode == "answer"
    assert outfit_dec.include_image is True

    # Multi-app workflow escalates to heavy model
    multi_dec = cloud_policy.evaluate("find the assignment in downloads, open gmail and prepare an email")
    assert multi_dec.should_escalate is True
    assert multi_dec.use_heavy_model is True

    # Repeated local failures trigger escalation
    fail_dec = cloud_policy.evaluate("click the weird icon", consecutive_local_failures=2)
    assert fail_dec.should_escalate is True
    assert fail_dec.reason == "repeated_failures"


def test_gemini_adapter_enforces_privacy_api_key_and_quota_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    # Local-only blocks even if client is injected
    with pytest.raises(CloudPrivacyError):
        GeminiCloudAdapter(
            AppSettings(local_only=True, cloud_escalation_enabled=True),
            client=_FakeGenaiClient(lambda **_: SimpleNamespace(text="hi")),
        ).answer_reasoning("hello")

    # Missing API key raises clean GeminiAuthError without burning quota
    quota = DailyQuotaTracker(limit=2)
    no_key_adapter = GeminiCloudAdapter(_cloud_settings(), quota_tracker=quota, connectivity_fn=lambda: True)
    with pytest.raises(GeminiAuthError):
        no_key_adapter.answer_reasoning("draft an email")
    assert quota.used_today == 0

    # Daily limit blocks call #limit+1 and resets on next day
    day = [dt.date(2026, 12, 19)]
    daily = DailyQuotaTracker(limit=2, date_fn=lambda: day[0])
    fake = _FakeGenaiClient(lambda **_: SimpleNamespace(text="Subject: Hi\nBody"))
    adapter = GeminiCloudAdapter(_cloud_settings(), quota_tracker=daily, client=fake)
    assert "Subject:" in adapter.answer_reasoning("write an email")
    assert "Subject:" in adapter.answer_reasoning("write another email")
    with pytest.raises(GeminiQuotaExceededError):
        adapter.answer_reasoning("one more")

    day[0] = dt.date(2026, 12, 20)
    assert daily.remaining_today == 2


def test_gemini_coordinates_0_999_safety_decision_and_image_compression(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _sample_frame(1600, 1000)
    compressed = shrink_image_for_cloud(frame.png_bytes, max_dimension=768)
    assert compressed.startswith(b"\xff\xd8")  # JPEG header
    assert len(compressed) < len(frame.png_bytes)
    with Image.open(io.BytesIO(compressed)) as out_img:
        assert max(out_img.size) <= 768

    # Computer-use 0..999 -> shared 0..1000 + require_confirmation forces DESTRUCTIVE
    cu_action = map_computer_use_action(
        "click_at",
        {"x": 999, "y": 0, "intent": "Submit order button", "safety_decision": "require_confirmation"},
        model="gemini-4-hydrogen",
        instruction="checkout",
        frame=frame,
    )
    assert (cu_action.x, cu_action.y) == (1000, 0)
    assert cu_action.risk_category == RiskCategory.DESTRUCTIVE
    assert cu_action.requires_confirmation is True
    assert cu_action.metadata.source_tier == SourceTier.CLOUD_VLM

    with pytest.raises(GeminiOutputError):
        map_computer_use_action(
            "click_at",
            {"x": 1200, "y": 100},
            model="gemini-4-hydrogen",
            instruction="bad coords",
        )

    # Logs must never leak API keys, prompts, or image bytes
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER_SECRET_TEST_KEY_12345")
    fake = _FakeGenaiClient(
        lambda **_: SimpleNamespace(
            text=json.dumps({
                "action_type": "CLICK",
                "target_description": "Open menu",
                "x": 999,
                "y": 500,
                "risk_category": "safe",
                "reasoning": "Top right",
            })
        )
    )
    adapter = GeminiCloudAdapter(_cloud_settings(), client=fake)
    with caplog.at_level(logging.INFO, logger="liveagent"):
        proposed = adapter.propose_action("SECRET_PRIVATE_PROMPT_XYZ", frame)
    assert (proposed.x, proposed.y) == (1000, 501)
    assert "SUPER_SECRET_TEST_KEY_12345" not in caplog.text
    assert "SECRET_PRIVATE_PROMPT_XYZ" not in caplog.text


def test_gemini_rate_limit_retry_offline_fallback_and_kill_switch() -> None:
    attempts = [0]

    def always_429(**_: Any) -> Any:
        attempts[0] += 1
        err = RuntimeError("429 RESOURCE_EXHAUSTED")
        err.code = 429  # type: ignore[attr-defined]
        raise err

    sleeps: list[float] = []
    adapter = GeminiCloudAdapter(
        _cloud_settings(gemini_max_retries=1),
        client=_FakeGenaiClient(always_429),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(GeminiRateLimitError):
        adapter.answer_reasoning("write a note")
    assert attempts[0] == 2
    assert len(sleeps) == 1

    # Offline connectivity check fails immediately without retrying
    offline_adapter = GeminiCloudAdapter(
        _cloud_settings(),
        client=_FakeGenaiClient(lambda **_: SimpleNamespace(text="should not run")),
        connectivity_fn=lambda: False,
    )
    with pytest.raises(GeminiUnavailableError, match="No internet"):
        offline_adapter.answer_reasoning("hello")

    # DesktopAgent falls back cleanly to local VLM when Gemini fails
    class _CountingLocalVision:
        def __init__(self) -> None:
            self.called = False

        def propose_action(self, instruction: str, frame: ScreenFrame) -> Action:
            self.called = True
            return Action(
                action_type=ActionType.WAIT,
                target_description="Local fallback wait",
                wait_seconds=1.0,
                metadata=ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="ollama"),
            )

    class _FakeCapturer:
        def capture(self, monitor_id: int = 1, max_dimension: int | None = None) -> ScreenFrame:
            return _sample_frame(640, 480)

    local_vlm = _CountingLocalVision()
    ks = KillSwitch()
    agent = DesktopAgent(
        _cloud_settings(dry_run=True),
        capturer=_FakeCapturer(),
        vision_model=local_vlm,
        cloud_model=offline_adapter,
        kill_switch=ks,
    )
    outcome = agent.handle_instruction("find the file in downloads, open gmail and prepare an email")
    assert local_vlm.called is True
    assert outcome.status == "dry_run"
    assert outcome.tier_used == SourceTier.LOCAL_VLM


def test_cloud_status_never_prints_secret_and_reflex_stays_isolated(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "NEVER_PRINT_ME_999")
    assert cli_main(["--cloud-status"]) == 0
    out = capsys.readouterr().out
    assert "API key set   : True" in out
    assert "NEVER_PRINT_ME_999" not in out
    assert "Local-only    : True" in out

    probe = "\n".join([
        "import sys",
        "from liveagent.reflex import ReflexMatcher",
        "assert ReflexMatcher().match('open a new tab') is not None",
        "for mod in ('httpx', 'mss', 'playwright', 'pywinauto', 'google'):",
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'",
    ])
    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
