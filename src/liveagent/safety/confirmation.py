"""Confirmation providers enforcing deliberate user approval before execution."""

from __future__ import annotations

from collections.abc import Callable

from liveagent.actions.schema import Action, RiskCategory
from liveagent.interfaces.backend import ConfirmationDecision


class AutoDenyConfirmationProvider:
    """Fail-closed confirmation provider for non-interactive runs."""

    def confirm(self, action: Action, reason: str) -> ConfirmationDecision:
        return ConfirmationDecision(
            approved=False,
            reason=f"Denied automatically (non-interactive mode): {reason}",
        )


class CallbackConfirmationProvider:
    """Delegates confirmation to an explicit callback function."""

    def __init__(self, callback: Callable[[Action, str], ConfirmationDecision | bool]) -> None:
        self._callback = callback

    def confirm(self, action: Action, reason: str) -> ConfirmationDecision:
        result = self._callback(action, reason)
        if isinstance(result, ConfirmationDecision):
            return result
        return ConfirmationDecision(
            approved=bool(result),
            reason="Approved by callback" if result else "Denied by callback",
        )


class ConsoleConfirmationProvider:
    """Interactive terminal prompt requiring explicit approval (stricter for destructive)."""

    def __init__(self, input_fn: Callable[[str], str] = input) -> None:
        self._input = input_fn

    def confirm(self, action: Action, reason: str) -> ConfirmationDecision:
        is_destructive = action.risk_category == RiskCategory.DESTRUCTIVE or "Destructive" in reason
        summary = (
            f"\n[CONFIRMATION REQUIRED]\n"
            f"  Action : {action.action_type.value}\n"
            f"  Target : {action.target_description}\n"
            f"  Source : {action.metadata.source_tier.value} ({action.metadata.provider})\n"
            f"  Policy : {reason}\n"
        )
        if action.x is not None and action.y is not None:
            summary += f"  Coords : ({action.x}, {action.y}) [{action.coordinate_space.value}]\n"
        if action.target is not None:
            t = action.target
            parts = [
                f"{k}={v!r}"
                for k, v in (
                    ("role", t.role),
                    ("name", t.name),
                    ("label", t.label),
                    ("text", t.text),
                    ("automation_id", t.automation_id),
                    ("css", t.css_selector),
                    ("window", t.window_title),
                )
                if v
            ]
            if t.index:
                parts.append(f"index={t.index}")
            summary += f"  Locator: {', '.join(parts)}\n"
        if action.modifiers:
            summary += f"  Mods   : {'+'.join(action.modifiers)}\n"
        if action.keys:
            summary += f"  Keys   : {'+'.join(action.keys)}\n"
        if action.key:
            summary += f"  Key    : {action.key}\n"
        if action.scroll_dx or action.scroll_dy:
            summary += f"  Scroll : dx={action.scroll_dx}, dy={action.scroll_dy}\n"
        if action.wait_seconds is not None:
            summary += f"  Wait   : {action.wait_seconds:.2f}s\n"
        if action.text:
            summary += f"  Text   : {action.text!r}\n"

        prompt = (
            summary + "Type 'confirm' to execute this destructive action (anything else cancels): "
            if is_destructive
            else summary + "Execute this action? [y/N]: "
        )
        try:
            reply = self._input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return ConfirmationDecision(approved=False, reason="Confirmation interrupted")
        approved = reply == "confirm" if is_destructive else reply in {"y", "yes"}
        return ConfirmationDecision(
            approved=approved,
            reason="User approved" if approved else "User declined",
        )
