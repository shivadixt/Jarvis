"""Focused tests for safe app launcher and multi-step DesktopWorkflowRunner."""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

from liveagent.actions.app_launcher import (
    AppLaunchError,
    build_gmail_compose_url,
    open_app,
    resolve_app,
    resolve_site_url,
    validate_web_url,
)
from liveagent.actions.schema import ActionType
from liveagent.config import AppSettings
from liveagent.core.workflow import DesktopWorkflowRunner, parse_email_draft
from liveagent.interfaces.backend import ExecutionResult
from liveagent.safety.kill_switch import KillSwitch


class _FakeDriver:
    def __init__(self) -> None:
        self.typed: list[str] = []
        self.keys: list[str] = []

    def type_text(self, text: str) -> None:
        self.typed.append(text)

    def press_key(self, key: str, modifiers: list[str] | None = None) -> None:
        self.keys.append(key)


class _FakeUIA:
    def __init__(self, *, succeed: bool = True) -> None:
        self._succeed = succeed
        self.called = False

    def execute(self, action: object) -> ExecutionResult:
        self.called = True
        return ExecutionResult(
            success=self._succeed,
            action_id="1",
            action_type=ActionType.CLICK,
            executed=self._succeed,
            dry_run=False,
            message="ok" if self._succeed else "not found",
            backend_used="uia",
        )


class _FakeCloud:
    def __init__(self, reply: str) -> None:
        self._reply = reply
        self.calls: list[str] = []

    def answer_reasoning(self, instruction: str, frame: object = None, *, use_heavy_model: bool = False) -> str:
        self.calls.append(instruction)
        return self._reply


def test_app_launcher_allowlist_and_url_validation() -> None:
    assert resolve_app("notes") is not None
    assert resolve_app("camera") is not None
    assert resolve_app("chrome") is not None
    assert resolve_app("powershell") is None  # Dangerous shells NOT allowlisted!
    assert resolve_app("cmd") is None

    with pytest.raises(AppLaunchError):
        open_app("powershell")
    with pytest.raises(AppLaunchError):
        validate_web_url("javascript:alert(1)")
    with pytest.raises(AppLaunchError):
        validate_web_url("file:///C:/Windows/System32")

    assert resolve_site_url("youtube") == "https://www.youtube.com"
    assert resolve_site_url("github.com") == "https://github.com"

    compose = build_gmail_compose_url(subject="Lab Reschedule", body="Hello Professor", to="prof@uni.edu")
    parsed = urlparse(compose)
    qs = parse_qs(parsed.query)
    assert parsed.netloc == "mail.google.com"
    assert qs["su"] == ["Lab Reschedule"]
    assert qs["body"] == ["Hello Professor"]
    assert qs["to"] == ["prof@uni.edu"]


def test_open_notepad_and_write_workflow_dry_run_and_execute() -> None:
    launched: list[str] = []
    driver = _FakeDriver()

    dry_runner = DesktopWorkflowRunner(
        AppSettings(dry_run=True),
        open_app_fn=lambda name: launched.append(name) or f"Opened {name}",
        input_driver=driver,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
        focus_window_fn=lambda _: True,
    )
    dry_res = dry_runner.run("open notepad and write buy milk tomorrow")
    assert dry_res.matched is True
    assert dry_res.status == "dry_run"
    assert launched == []
    assert driver.typed == []

    live_runner = DesktopWorkflowRunner(
        AppSettings(dry_run=False),
        open_app_fn=lambda name: launched.append(name) or f"Opened {name}",
        input_driver=driver,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
        focus_window_fn=lambda _: True,
    )
    live_res = live_runner.run("open notes and write buy milk tomorrow")
    assert live_res.status == "executed"
    assert launched == ["notepad"]
    assert driver.typed == ["buy milk tomorrow"]

    # Destructive text pauses before typing
    blocked_res = live_runner.run("open notepad and write rm -rf /")
    assert blocked_res.status == "needs_review"
    assert driver.typed == ["buy milk tomorrow"]


def test_open_camera_and_take_picture_prefers_uia_then_space_fallback() -> None:
    launched: list[str] = []
    driver = _FakeDriver()
    uia_ok = _FakeUIA(succeed=True)

    runner = DesktopWorkflowRunner(
        AppSettings(dry_run=False),
        open_app_fn=lambda name: launched.append(name) or f"Opened {name}",
        uia_backend=uia_ok,  # type: ignore[arg-type]
        input_driver=driver,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
        focus_window_fn=lambda _: True,
    )
    res = runner.run("open camera and take a picture")
    assert res.status == "executed"
    assert launched == ["camera"]
    assert uia_ok.called is True
    assert driver.keys == []

    # Fallback presses Space when UIA button isn't exposed
    uia_miss = _FakeUIA(succeed=False)
    fallback_runner = DesktopWorkflowRunner(
        AppSettings(dry_run=False),
        uia_backend=uia_miss,  # type: ignore[arg-type]
        input_driver=driver,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
        focus_window_fn=lambda _: True,
    )
    snap_res = fallback_runner.run("click a picture")
    assert snap_res.status == "executed"
    assert driver.keys == ["space"]


def test_email_workflow_drafts_once_opens_prefilled_gmail_and_never_auto_sends() -> None:
    opened_urls: list[str] = []
    cloud = _FakeCloud("Subject: Rescheduling Lab\n\nDear Professor,\nCan we move tomorrow's lab?")
    settings = AppSettings(dry_run=False, local_only=False, cloud_escalation_enabled=True)

    subj, body = parse_email_draft("Subject: Hello\n\nBody text")
    assert (subj, body) == ("Hello", "Body text")

    runner = DesktopWorkflowRunner(
        settings,
        cloud_model=cloud,  # type: ignore[arg-type]
        open_url_fn=lambda url: opened_urls.append(url) or "Opened mail.google.com",
    )
    res = runner.run("write an email to prof@uni.edu asking to reschedule tomorrow's lab")
    assert res.matched is True
    assert res.status == "needs_review"
    assert len(cloud.calls) == 1
    assert len(opened_urls) == 1
    qs = parse_qs(urlparse(opened_urls[0]).query)
    assert qs["to"] == ["prof@uni.edu"]
    assert qs["su"] == ["Rescheduling Lab"]
    assert "tomorrow's lab" in qs["body"][0]


def test_workflow_respects_kill_switch() -> None:
    ks = KillSwitch()
    ks.trigger("Emergency stop")
    launched: list[str] = []
    runner = DesktopWorkflowRunner(
        AppSettings(dry_run=False),
        kill_switch=ks,
        open_app_fn=lambda name: launched.append(name) or "ok",
    )
    res = runner.run("open camera")
    assert res.status == "blocked"
    assert launched == []
