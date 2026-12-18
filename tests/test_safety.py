"""Focused unit tests for SafetyPolicyEngine, confirmation, and KillSwitch."""

from __future__ import annotations

import pytest

from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    RiskCategory,
    SourceTier,
)
from liveagent.config import AppSettings
from liveagent.safety import (
    AutoDenyConfirmationProvider,
    ConsoleConfirmationProvider,
    EmergencyStopError,
    KillSwitch,
    SafetyPolicyEngine,
    parse_hotkey_spec,
)


def _vlm_action(
    *,
    action_type: ActionType = ActionType.CLICK,
    target: str = "Click button",
    risk: RiskCategory = RiskCategory.SAFE,
    requires_confirmation: bool = False,
    keys: list[str] | None = None,
    key: str | None = None,
    text: str | None = None,
    tier: SourceTier = SourceTier.LOCAL_VLM,
) -> Action:
    kwargs: dict[str, object] = {
        "action_type": action_type,
        "target_description": target,
        "risk_category": risk,
        "requires_confirmation": requires_confirmation,
        "metadata": ActionMetadata(source_tier=tier, provider="test"),
    }
    if action_type in {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.MOVE}:
        kwargs["x"] = 500
        kwargs["y"] = 500
    if keys is not None:
        kwargs["keys"] = keys
    if key is not None:
        kwargs["key"] = key
    if text is not None:
        kwargs["text"] = text
    return Action(**kwargs)  # type: ignore[arg-type]


def test_destructive_action_cannot_bypass_confirmation_even_if_model_says_safe() -> None:
    settings = AppSettings(dry_run=False, require_confirmation=False)
    policy = SafetyPolicyEngine(settings)

    # Model falsely claims safe & no confirmation for deleting a file or sending email
    delete_action = _vlm_action(
        target="Click permanently delete file button",
        risk=RiskCategory.SAFE,
        requires_confirmation=False,
    )
    decision = policy.evaluate(delete_action, user_instruction="delete old backup")
    assert decision.allowed is True
    assert decision.effective_risk == RiskCategory.DESTRUCTIVE
    assert decision.requires_confirmation is True

    email_action = _vlm_action(
        target="Click Send Email button",
        risk=RiskCategory.SAFE,
        requires_confirmation=False,
    )
    email_decision = policy.evaluate(email_action, user_instruction="send email to manager")
    assert email_decision.effective_risk == RiskCategory.DESTRUCTIVE
    assert email_decision.requires_confirmation is True

    hotkey_action = _vlm_action(
        action_type=ActionType.HOTKEY,
        target="Close window",
        keys=["alt", "f4"],
        risk=RiskCategory.SAFE,
        requires_confirmation=False,
    )
    hotkey_decision = policy.evaluate(hotkey_action)
    assert hotkey_decision.effective_risk == RiskCategory.DESTRUCTIVE
    assert hotkey_decision.requires_confirmation is True


def test_ai_proposed_action_always_requires_confirmation_by_default() -> None:
    settings = AppSettings(dry_run=False, require_confirmation=True)
    policy = SafetyPolicyEngine(settings)

    action = _vlm_action(
        target="Click settings icon",
        risk=RiskCategory.SAFE,
        requires_confirmation=False,
    )
    decision = policy.evaluate(action, user_instruction="open settings")

    assert decision.allowed is True
    assert decision.requires_confirmation is True


def test_local_only_blocks_cloud_actions() -> None:
    settings = AppSettings(local_only=True)
    policy = SafetyPolicyEngine(settings)
    cloud_action = _vlm_action(tier=SourceTier.CLOUD_VLM)

    decision = policy.evaluate(cloud_action)
    assert decision.allowed is False
    assert decision.blocked_reason is not None


def test_repeated_failures_block_further_actions_until_reset() -> None:
    settings = AppSettings(dry_run=False)
    policy = SafetyPolicyEngine(settings, max_consecutive_failures=2)
    safe_action = _vlm_action()

    policy.record_failure()
    assert policy.evaluate(safe_action).allowed is True

    policy.record_failure()
    blocked = policy.evaluate(safe_action)
    assert blocked.allowed is False
    assert "consecutive failures" in (blocked.blocked_reason or "")

    policy.reset_failures()
    assert policy.evaluate(safe_action).allowed is True


def test_kill_switch_stops_actions_and_requires_deliberate_reset() -> None:
    ks = KillSwitch(hotkey="ctrl+alt+backspace")
    settings = AppSettings(dry_run=False)
    policy = SafetyPolicyEngine(settings, kill_switch=ks)

    ks.trigger("User pressed emergency stop")
    assert ks.is_triggered() is True
    with pytest.raises(EmergencyStopError):
        ks.ensure_active()

    decision = policy.evaluate(_vlm_action())
    assert decision.allowed is False

    with pytest.raises(ValueError, match="confirm=True"):
        ks.reset()

    ks.reset(confirm=True)
    ks.ensure_active()
    assert policy.evaluate(_vlm_action()).allowed is True


def test_parse_hotkey_spec_and_confirmation_providers() -> None:
    mods, vk = parse_hotkey_spec("ctrl+alt+backspace")
    assert mods != 0
    assert vk == 0x08

    with pytest.raises(ValueError):
        parse_hotkey_spec("backspace")

    deny = AutoDenyConfirmationProvider()
    assert deny.confirm(_vlm_action(), "test").approved is False

    destructive = _vlm_action(target="Send payment", risk=RiskCategory.DESTRUCTIVE)
    # "y" alone must NOT approve destructive actions; requires "confirm"
    assert ConsoleConfirmationProvider(lambda _: "y").confirm(destructive, "Destructive").approved is False
    assert ConsoleConfirmationProvider(lambda _: "confirm").confirm(destructive, "Destructive").approved is True


def test_windows_kill_switch_hotkey_thread_starts_and_stops_cleanly() -> None:
    ks = KillSwitch(hotkey="ctrl+alt+backspace")
    with ks:
        assert ks.is_triggered() is False
    assert ks._thread is None


def test_policy_catches_typed_shell_deletions_and_confirmation_handles_interrupts() -> None:
    policy = SafetyPolicyEngine(AppSettings(dry_run=False))

    typed_del = _vlm_action(
        action_type=ActionType.TYPE_TEXT,
        target="Type into terminal",
        text="del important.txt",
    )
    assert policy.evaluate(typed_del).effective_risk == RiskCategory.DESTRUCTIVE

    typed_cmd = _vlm_action(
        action_type=ActionType.TYPE_TEXT,
        target="Type command",
        text="cmd /c dir",
    )
    assert policy.evaluate(typed_cmd).effective_risk == RiskCategory.DESTRUCTIVE

    lock_hotkey = _vlm_action(
        action_type=ActionType.HOTKEY,
        target="Lock screen",
        keys=["win", "l"],
    )
    assert policy.evaluate(lock_hotkey).effective_risk == RiskCategory.DESTRUCTIVE

    seen_prompts: list[str] = []

    def interrupted_input(prompt: str) -> str:
        seen_prompts.append(prompt)
        raise EOFError()

    scroll_action = Action(
        action_type=ActionType.SCROLL,
        target_description="Scroll window",
        scroll_dy=-5,
        metadata=ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="test"),
    )
    decision = ConsoleConfirmationProvider(interrupted_input).confirm(scroll_action, "Check scroll")
    assert decision.approved is False
    assert "Scroll : dx=0, dy=-5" in seen_prompts[0]


