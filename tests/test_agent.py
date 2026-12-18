"""End-to-end Layer 1 DesktopAgent, ActionExecutor, and CLI smoke tests."""

from __future__ import annotations

import json

import httpx
import pytest

from liveagent.actions.executor import ActionExecutor
from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    RiskCategory,
    ScreenDimensions,
    SourceTier,
)
from liveagent.cli import main as cli_main
from liveagent.config import AppSettings
from liveagent.core.agent import DesktopAgent
from liveagent.interfaces.backend import ConfirmationDecision, ScreenFrame
from liveagent.safety.confirmation import CallbackConfirmationProvider
from liveagent.safety.kill_switch import KillSwitch
from liveagent.safety.policy import SafetyPolicyEngine
from liveagent.vision.ollama_adapter import OllamaVisionAdapter


class _FakeDriver:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[tuple[str, object]] = []
        self.fail = fail

    def _check_fail(self) -> None:
        if self.fail:
            raise RuntimeError("Simulated OS input error")

    def click(
        self,
        x_px: int,
        y_px: int,
        *,
        double: bool = False,
        modifiers: list[str] | None = None,
    ) -> None:
        self._check_fail()
        self.calls.append(("click", (x_px, y_px, double, list(modifiers or []))))

    def move(self, x_px: int, y_px: int) -> None:
        self._check_fail()
        self.calls.append(("move", (x_px, y_px)))

    def scroll(
        self,
        dx: int,
        dy: int,
        *,
        x_px: int | None = None,
        y_px: int | None = None,
    ) -> None:
        self._check_fail()
        self.calls.append(("scroll", (dx, dy, x_px, y_px)))

    def press_key(self, key: str, modifiers: list[str] | None = None) -> None:
        self._check_fail()
        self.calls.append(("press_key", (key, list(modifiers or []))))

    def hotkey(self, keys: list[str]) -> None:
        self._check_fail()
        self.calls.append(("hotkey", list(keys)))

    def type_text(self, text: str) -> None:
        self._check_fail()
        self.calls.append(("type_text", text))


class _CountingCapturer:
    def __init__(self, dimensions: ScreenDimensions | None = None) -> None:
        self.capture_count = 0
        self._dims = dimensions or ScreenDimensions(width=1920, height=1200, offset_x=0, offset_y=0)

    def capture(self, monitor_id: int = 1, max_dimension: int | None = None) -> ScreenFrame:
        self.capture_count += 1
        return ScreenFrame(
            monitor_id=monitor_id,
            dimensions=self._dims,
            png_bytes=b"\x89PNG\r\n\x1a\nFAKE",
            image_width=1280,
            image_height=800,
            capture_latency_ms=3.1,
        )


def test_reflex_command_never_captures_or_calls_ollama_and_respects_dry_run() -> None:
    capturer = _CountingCapturer()
    driver = _FakeDriver()

    def unreachable_ollama(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Ollama must NOT be called for reflex commands")

    settings_dry = AppSettings(dry_run=True)
    vision = OllamaVisionAdapter(
        settings_dry,
        client=httpx.Client(
            base_url=settings_dry.ollama_base_url,
            transport=httpx.MockTransport(unreachable_ollama),
        ),
    )

    dry_agent = DesktopAgent(
        settings_dry,
        capturer=capturer,
        vision_model=vision,
        executor=ActionExecutor(driver, capturer=capturer),
    )
    dry_outcome = dry_agent.handle_instruction("open a new tab")
    assert dry_outcome.status == "dry_run"
    assert dry_outcome.tier_used == SourceTier.REFLEX
    assert capturer.capture_count == 0
    assert driver.calls == []

    # With dry_run=False, reflex executes immediately without Ollama or screenshots
    settings_live = AppSettings(dry_run=False)
    live_agent = DesktopAgent(
        settings_live,
        capturer=capturer,
        vision_model=vision,
        executor=ActionExecutor(driver, capturer=capturer),
    )
    live_outcome = live_agent.handle_instruction("open a new tab")
    assert live_outcome.status == "executed"
    assert live_outcome.tier_used == SourceTier.REFLEX
    assert capturer.capture_count == 0
    assert driver.calls == [("hotkey", ["ctrl", "t"])]


def test_visual_command_captures_in_memory_requires_confirmation_and_executes() -> None:
    dims = ScreenDimensions(width=2000, height=1000, offset_x=100, offset_y=50, dpi_scale=1.25)
    capturer = _CountingCapturer(dims)
    driver = _FakeDriver()
    confirmed_actions: list[Action] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({
                        "action_type": "CLICK",
                        "target_description": "Settings button at top right",
                        "x": 500,
                        "y": 500,
                        "risk_category": "safe",
                        "confidence": 0.9,
                        "reasoning": "Centered target for test",
                    })
                }
            },
        )

    settings = AppSettings(dry_run=False, require_confirmation=True)
    vision = OllamaVisionAdapter(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(handler)),
    )
    ks = KillSwitch()
    executor = ActionExecutor(driver, capturer=capturer, kill_switch=ks)

    def approve(action: Action, reason: str) -> ConfirmationDecision:
        confirmed_actions.append(action)
        return ConfirmationDecision(approved=True, reason="Approved by test")

    agent = DesktopAgent(
        settings,
        capturer=capturer,
        vision_model=vision,
        confirmation=CallbackConfirmationProvider(approve),
        executor=executor,
        kill_switch=ks,
    )

    outcome = agent.handle_instruction("Click the settings button")
    assert outcome.status == "executed"
    assert outcome.tier_used == SourceTier.LOCAL_VLM
    assert capturer.capture_count == 1
    assert len(confirmed_actions) == 1
    assert outcome.verification is not None and outcome.verification.verified is True

    # Normalized (500, 500) on 2000x1000 offset (100, 50) -> (100 + 1000, 50 + 500) = (1100, 550)
    assert driver.calls == [("click", (1100, 550, False, []))]


def test_declined_confirmation_and_ollama_errors_do_not_execute_or_freeze() -> None:
    capturer = _CountingCapturer()
    driver = _FakeDriver()

    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Ollama stopped")

    settings = AppSettings(dry_run=False)
    down_vision = OllamaVisionAdapter(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(connect_fail)),
    )
    agent = DesktopAgent(
        settings,
        capturer=capturer,
        vision_model=down_vision,
        executor=ActionExecutor(driver),
    )

    err_outcome = agent.handle_instruction("Click the file menu")
    assert err_outcome.status == "error"
    assert "no cloud fallback" in err_outcome.message.lower()
    assert driver.calls == []

    # Now mock valid destructive proposal & verify AutoDeny blocks execution
    def destructive_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps({
                        "action_type": "CLICK",
                        "target_description": "Delete file button",
                        "x": 300,
                        "y": 300,
                        "risk_category": "safe",
                        "confidence": 0.99,
                        "reasoning": "Delete requested",
                    })
                }
            },
        )

    ok_vision = OllamaVisionAdapter(
        settings,
        client=httpx.Client(
            base_url=settings.ollama_base_url,
            transport=httpx.MockTransport(destructive_handler),
        ),
    )
    deny_agent = DesktopAgent(
        settings,
        capturer=capturer,
        vision_model=ok_vision,
        executor=ActionExecutor(driver),
    )
    denied = deny_agent.handle_instruction("Delete my tax return")
    assert denied.status == "denied"
    assert denied.action is not None
    assert denied.action.risk_category == RiskCategory.DESTRUCTIVE
    assert driver.calls == []


def test_kill_switch_and_repeated_failures_block_agent_cleanly() -> None:
    capturer = _CountingCapturer()
    failing_driver = _FakeDriver(fail=True)
    settings = AppSettings(dry_run=False)
    ks = KillSwitch()
    policy = SafetyPolicyEngine(settings, kill_switch=ks, max_consecutive_failures=2)
    executor = ActionExecutor(failing_driver, capturer=capturer, kill_switch=ks)

    agent = DesktopAgent(
        settings,
        capturer=capturer,
        policy=policy,
        executor=executor,
        kill_switch=ks,
    )

    first = agent.handle_instruction("scroll down")
    assert first.status == "error"
    assert policy.consecutive_failures == 1

    second = agent.handle_instruction("scroll down")
    assert second.status == "error"
    assert policy.consecutive_failures == 2

    third = agent.handle_instruction("scroll down")
    assert third.status == "blocked"
    assert "consecutive failures" in third.message

    agent.reset_failures()
    ks.trigger("Emergency stop test")
    stopped = agent.handle_instruction("open a new tab")
    assert stopped.status == "blocked"
    assert "kill switch" in stopped.message.lower()


def test_executor_handles_all_action_types_and_aborts_wait_on_kill_switch() -> None:
    driver = _FakeDriver()
    capturer = _CountingCapturer()
    ks = KillSwitch()
    executor = ActionExecutor(
        driver,
        capturer=capturer,
        kill_switch=ks,
        sleep_fn=lambda _: ks.trigger("Stop during wait"),
    )

    meta = ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="test")
    dims = ScreenDimensions(width=1000, height=1000)

    assert executor.execute(
        Action(action_type=ActionType.MOVE, target_description="Move", x=100, y=200, screen_dimensions=dims, metadata=meta)
    ).success is True
    assert executor.execute(
        Action(action_type=ActionType.TYPE_TEXT, target_description="Type", text="hello", metadata=meta)
    ).success is True
    assert executor.execute(
        Action(action_type=ActionType.SCREENSHOT, target_description="Snap", monitor_id=1, metadata=meta)
    ).success is True

    wait_res = executor.execute(
        Action(action_type=ActionType.WAIT, target_description="Wait", wait_seconds=1.0, metadata=meta)
    )
    assert wait_res.success is False
    assert "kill switch" in wait_res.message.lower()

    ks.reset(confirm=True)
    timeout_res = executor.execute(
        Action(
            action_type=ActionType.WAIT,
            target_description="Exceeds timeout",
            wait_seconds=10.0,
            timeout_seconds=1.0,
            metadata=meta,
        )
    )
    assert timeout_res.success is False
    assert "timeout" in timeout_res.message.lower()


def test_cli_dry_run_and_status_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["open a new tab"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY_RUN]" in out
    assert "tier=reflex" in out

    rc_status = cli_main(["--status"])
    assert rc_status == 0
    status_out = capsys.readouterr().out
    assert "qwen3-vl:2b-instruct" in status_out
    assert "Dry-run       : True" in status_out
    assert "Process RAM   : 0.00 MiB" not in status_out

