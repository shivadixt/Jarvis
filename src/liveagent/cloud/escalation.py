"""Deterministic escalation policy gating optional Gemini cloud usage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from liveagent.config import AppSettings
from liveagent.reflex.matcher import ReflexMatcher

EscalationReason = Literal[
    "none",
    "privacy_blocked",
    "reflex_local",
    "explicit_user",
    "multi_app",
    "complex_typing",
    "visual_qa",
    "repeated_failures",
    "unverified_local",
]

TaskMode = Literal["action", "answer"]

_EXPLICIT_CLOUD_RE = re.compile(
    r"\b(?:ask\s+gemini|use\s+gemini|use\s+cloud|with\s+gemini|ask\s+cloud)\b",
    re.IGNORECASE,
)

_VISUAL_HINT_RE = re.compile(
    r"\b(?:screen|look|see|photo|image|picture|outfit|wearing|wear|clothes|dress|shirt|"
    r"jacket|look\s+nice|look\s+good|click|button|icon|menu|verify\s+if\s+i)\b",
    re.IGNORECASE,
)

_VISUAL_QA_RE = re.compile(
    r"\b(?:outfit|wearing|look\s+nice|look\s+good|rate\s+my|how\s+do\s+i\s+look|"
    r"verify\s+if\s+i|describe\s+what|what\s+is\s+on\s+my\s+screen|explain\s+this\s+screen)\b",
    re.IGNORECASE,
)

_COMPLEX_TYPING_RE = re.compile(
    r"\b(?:write|draft|compose|reply\s+to|summarize|translate|rewrite|proofread)\b"
    r".*\b(?:email|e-?mail|mail|letter|message|essay|report|paragraph|post|bio|resume|note)\b"
    r"|\b(?:write\s+an?\s+email|draft\s+an?\s+email|compose\s+an?\s+email)\b",
    re.IGNORECASE,
)

_MULTI_APP_CONNECTOR_RE = re.compile(
    r"\b(?:and\s+then|after\s+that|open\s+it|switch\s+to\s+\w+\s+and|prepare\s+an?\s+email|"
    r"send\s+it\s+(?:on|via|in|to))\b",
    re.IGNORECASE,
)

_APP_KEYWORDS: tuple[str, ...] = (
    "chrome",
    "edge",
    "browser",
    "notepad",
    "word",
    "excel",
    "powerpoint",
    "outlook",
    "gmail",
    "email",
    "mail",
    "explorer",
    "downloads",
    "folder",
    "vscode",
    "vs code",
    "discord",
    "whatsapp",
    "slack",
    "teams",
    "terminal",
    "powershell",
)


@dataclass(frozen=True, slots=True)
class EscalationDecision:
    """Decision on whether to escalate an instruction to Gemini (and how)."""

    should_escalate: bool
    reason: EscalationReason
    task_mode: TaskMode = "action"
    include_image: bool = False
    use_heavy_model: bool = False
    blocked_by_privacy: bool = False
    detail: str = ""


class EscalationPolicy:
    """Conservative Free-Tier-friendly policy: keeps routine work local and rare work one-shot."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        reflex: ReflexMatcher | None = None,
        failure_threshold: int = 2,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self._settings = settings
        self._reflex = reflex or ReflexMatcher()
        self._failure_threshold = failure_threshold

    def evaluate(
        self,
        instruction: str,
        *,
        consecutive_local_failures: int = 0,
        local_verification_failed: bool = False,
    ) -> EscalationDecision:
        """Determine whether to keep local or escalate once to Gemini."""
        cleaned = instruction.strip()
        if not cleaned:
            return EscalationDecision(False, "none", detail="Empty instruction")

        # Never send deterministic reflex commands (tabs, shortcuts, scrolling) to cloud.
        if self._reflex.match(cleaned) is not None:
            return EscalationDecision(
                should_escalate=False,
                reason="reflex_local",
                detail="Deterministic reflex command stays local",
            )

        # Fail closed whenever privacy mode is Local-Only or cloud escalation is disabled.
        if self._settings.local_only is not False or self._settings.cloud_escalation_enabled is not True:
            return EscalationDecision(
                should_escalate=False,
                reason="privacy_blocked",
                blocked_by_privacy=True,
                detail="Local-Only mode is enabled or cloud escalation is disabled",
            )

        has_visual_hint = bool(_VISUAL_HINT_RE.search(cleaned))

        # 1. Explicit user cloud request.
        if _EXPLICIT_CLOUD_RE.search(cleaned):
            is_qa = bool(_VISUAL_QA_RE.search(cleaned) or "explain" in cleaned.lower() or "write" in cleaned.lower() or "draft" in cleaned.lower())
            return EscalationDecision(
                should_escalate=True,
                reason="explicit_user",
                task_mode="answer" if is_qa else "action",
                include_image=has_visual_hint,
                use_heavy_model=bool(_MULTI_APP_CONNECTOR_RE.search(cleaned)),
                detail="User explicitly requested Gemini assistance",
            )

        # 2. Visual Q&A / judgment (single resized photo/frame call, never a screenshot loop).
        if _VISUAL_QA_RE.search(cleaned):
            return EscalationDecision(
                should_escalate=True,
                reason="visual_qa",
                task_mode="answer",
                include_image=True,
                use_heavy_model=False,
                detail="Complex visual verification/judgment routed as one-shot image Q&A",
            )

        # 3. Complex writing / drafting (text-only: 0 image tokens!).
        if _COMPLEX_TYPING_RE.search(cleaned) or (
            len(cleaned) > 120 and re.search(r"\b(?:write|draft|compose|summarize)\b", cleaned, re.IGNORECASE)
        ):
            return EscalationDecision(
                should_escalate=True,
                reason="complex_typing",
                task_mode="answer",
                include_image=False,
                use_heavy_model=False,
                detail="Long or complex writing routed text-only to minimize token usage",
            )

        # 4. Multi-application workflows.
        lowered = cleaned.lower()
        matched_apps = {app for app in _APP_KEYWORDS if re.search(rf"\b{re.escape(app)}\b", lowered)}
        if len(matched_apps) >= 2 or _MULTI_APP_CONNECTOR_RE.search(cleaned):
            return EscalationDecision(
                should_escalate=True,
                reason="multi_app",
                task_mode="action",
                include_image=True,
                use_heavy_model=True,
                detail="Multi-application workflow escalated to Gemini",
            )

        # 5. Repeated local failures.
        if consecutive_local_failures >= self._failure_threshold:
            return EscalationDecision(
                should_escalate=True,
                reason="repeated_failures",
                task_mode="action",
                include_image=True,
                use_heavy_model=True,
                detail=f"Local model failed {consecutive_local_failures} consecutive times",
            )

        # 6. Local verification could not establish success.
        if local_verification_failed:
            return EscalationDecision(
                should_escalate=True,
                reason="unverified_local",
                task_mode="action",
                include_image=True,
                use_heavy_model=False,
                detail="Local verification could not confirm outcome",
            )

        return EscalationDecision(
            should_escalate=False,
            reason="none",
            detail="Task kept local to preserve offline privacy and Free-Tier quota",
        )
