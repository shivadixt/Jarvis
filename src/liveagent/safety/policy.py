"""Deterministic safety policy engine independent of AI model confidence or flags."""

from __future__ import annotations

import re
from dataclasses import dataclass

from liveagent.actions.schema import Action, ActionType, RiskCategory, SourceTier
from liveagent.config import AppSettings
from liveagent.safety.kill_switch import KillSwitch

# Patterns indicating high-consequence or irreversible desktop actions.
_DESTRUCTIVE_TEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "file deletion or erasure",
        re.compile(
            r"\b(delete|remove|erase|unlink|rmdir|rm\s+-|del\s+/|format|wipe|empty\s+recycle|permanently\s+delete|shred)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sending messages or emails",
        re.compile(
            r"\b(send\s+(?:the\s+)?(?:e-?mail|mail|message|chat|dm|reply|text)|reply\s+all|publish|post\s+message)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "financial transaction or payment",
        re.compile(
            r"\b(pay|payment|checkout|purchase|buy\s+now|place\s+order|confirm\s+order|wire\s+transfer|bank\s+transfer|credit\s+card)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "form submission or authorization",
        re.compile(
            r"\b(submit\s+(?:the\s+)?form|submit\s+application|authorize|grant\s+access|accept\s+and\s+submit)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sharing private or sensitive data",
        re.compile(
            r"\b(share\s+(?:private|file|document)|upload\s+(?:file|document|screenshot)|password|api\s*key|secret\s*key|private\s*key|ssn)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system shutdown or elevated shell execution",
        re.compile(
            r"\b(shutdown|restart\s+pc|regedit|powershell|cmd(?:\.exe)?(?:\s+/[ck])?|format\s+[a-z]:)\b",
            re.IGNORECASE,
        ),
    ),
)

_TYPED_SHELL_DELETE_RE = re.compile(r"\b(?:del|rm)\s+\S+", re.IGNORECASE)

_DESTRUCTIVE_HOTKEYS: tuple[frozenset[str], ...] = (
    frozenset({"alt", "f4"}),
    frozenset({"shift", "delete"}),
    frozenset({"ctrl", "alt", "delete"}),
    frozenset({"win", "r"}),
    frozenset({"win", "l"}),
)


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Outcome of independent deterministic safety evaluation."""

    allowed: bool
    dry_run: bool
    requires_confirmation: bool
    effective_risk: RiskCategory
    reasons: tuple[str, ...]
    blocked_reason: str | None = None


class SafetyPolicyEngine:
    """Enforces dry-run, destructive-action confirmation, local-only, and failure limits."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        kill_switch: KillSwitch | None = None,
        max_consecutive_failures: int = 3,
    ) -> None:
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        self._settings = settings
        self._kill_switch = kill_switch
        self._max_consecutive_failures = max_consecutive_failures
        self._consecutive_failures = 0

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def record_success(self) -> None:
        self._consecutive_failures = 0

    def record_failure(self) -> None:
        self._consecutive_failures += 1

    def reset_failures(self) -> None:
        self._consecutive_failures = 0

    def evaluate(
        self,
        action: Action,
        *,
        user_instruction: str = "",
    ) -> PolicyDecision:
        """Evaluate an Action independently of model confidence or model-set flags."""
        if self._kill_switch is not None and self._kill_switch.is_triggered():
            return PolicyDecision(
                allowed=False,
                dry_run=True,
                requires_confirmation=True,
                effective_risk=RiskCategory.DESTRUCTIVE,
                reasons=("Emergency kill switch is active",),
                blocked_reason=self._kill_switch.reason or "Emergency stop active",
            )

        if self._consecutive_failures >= self._max_consecutive_failures:
            return PolicyDecision(
                allowed=False,
                dry_run=True,
                requires_confirmation=True,
                effective_risk=action.risk_category,
                reasons=("Repeated consecutive execution failures reached safety limit",),
                blocked_reason=(
                    f"Blocked after {self._consecutive_failures} consecutive failures; "
                    "reset failures before continuing"
                ),
            )

        if self._settings.local_only and action.metadata.source_tier == SourceTier.CLOUD_VLM:
            return PolicyDecision(
                allowed=False,
                dry_run=True,
                requires_confirmation=True,
                effective_risk=action.risk_category,
                reasons=("Local-Only privacy mode blocks cloud actions",),
                blocked_reason="Blocked: Local-Only mode forbids cloud-originated actions",
            )

        reasons: list[str] = []
        effective_risk = action.risk_category

        haystack_parts = [
            user_instruction,
            action.target_description,
            action.text or "",
            action.metadata.reasoning or "",
        ]
        if action.target is not None:
            haystack_parts.extend(
                part
                for part in (
                    action.target.role,
                    action.target.name,
                    action.target.label,
                    action.target.text,
                    action.target.automation_id,
                    action.target.window_title,
                    action.target.app_name,
                )
                if part
            )
        haystack = " | ".join(part for part in haystack_parts if part)

        for label, pattern in _DESTRUCTIVE_TEXT_PATTERNS:
            if pattern.search(haystack):
                effective_risk = RiskCategory.DESTRUCTIVE
                reasons.append(f"Destructive pattern detected: {label}")

        if action.action_type == ActionType.TYPE_TEXT and action.text:
            if _TYPED_SHELL_DELETE_RE.search(action.text):
                effective_risk = RiskCategory.DESTRUCTIVE
                reasons.append("Destructive pattern detected: typed shell file deletion command")

        hotkey_set = frozenset(action.keys) | frozenset(action.modifiers) | (
            frozenset({action.key}) if action.key else frozenset()
        )
        for combo in _DESTRUCTIVE_HOTKEYS:
            if combo.issubset(hotkey_set):
                effective_risk = RiskCategory.DESTRUCTIVE
                reasons.append(f"High-risk key combination detected: {'+'.join(sorted(combo))}")

        if action.key == "delete" and action.metadata.source_tier != SourceTier.REFLEX:
            effective_risk = RiskCategory.DESTRUCTIVE
            reasons.append("AI-proposed Delete key requires destructive confirmation")

        # Confirmation cannot be bypassed for destructive actions or AI-proposed actions.
        requires_confirmation = action.requires_confirmation
        if effective_risk == RiskCategory.DESTRUCTIVE:
            requires_confirmation = True
        elif action.metadata.source_tier != SourceTier.REFLEX and self._settings.require_confirmation:
            requires_confirmation = True
            reasons.append("AI-proposed actions require explicit user confirmation")

        if not reasons:
            reasons.append("No destructive indicators detected")

        return PolicyDecision(
            allowed=True,
            dry_run=self._settings.dry_run,
            requires_confirmation=requires_confirmation,
            effective_risk=effective_risk,
            reasons=tuple(reasons),
        )
