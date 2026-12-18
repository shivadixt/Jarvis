"""Multi-step desktop workflow runner (Notepad, Camera photo, Chrome/Gmail compose, etc.)."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from liveagent.accessibility.uia_backend import WindowsUIABackend
from liveagent.actions.app_launcher import (
    AppLaunchError,
    build_gmail_compose_url,
    open_app,
    open_url_in_user_browser,
    resolve_app,
    resolve_site_url,
)
from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    RiskCategory,
    SourceTier,
    StructuredTarget,
)
from liveagent.actions.win32_input import Win32InputDriver
from liveagent.cloud.gemini_adapter import GeminiCloudAdapter, GeminiError
from liveagent.config import AppSettings
from liveagent.safety.kill_switch import EmergencyStopError, KillSwitch
from liveagent.safety.policy import SafetyPolicyEngine

logger = logging.getLogger(__name__)

_POLITE_PREFIX_RE = re.compile(r"^(?:please|can you|could you|hey|jarvis|ok|okay)\s+", re.IGNORECASE)

_OPEN_AND_WRITE_RE = re.compile(
    r"^open\s+(?P<app>notepad|notes|note)\s+(?:and\s+)?(?:write|type)\s+(?P<text>.+)$",
    re.IGNORECASE,
)

_OPEN_CAMERA_AND_PHOTO_RE = re.compile(
    r"^open\s+(?:the\s+)?camera\s+(?:and\s+)?(?:take|click|capture|snap)\s+(?:a\s+|the\s+)?(?:photo|picture|pic|selfie)$",
    re.IGNORECASE,
)

_TAKE_PHOTO_RE = re.compile(
    r"^(?:take|click|capture|snap)\s+(?:a\s+|the\s+)?(?:photo|picture|pic|selfie)(?:\s+in\s+camera)?$",
    re.IGNORECASE,
)

_OPEN_TARGET_RE = re.compile(
    r"^open\s+(?:the\s+|my\s+)?(?P<target>.+?)(?:\s+app)?$",
    re.IGNORECASE,
)

_EMAIL_WORKFLOW_RE = re.compile(
    r"\b(?:write|draft|compose|send)\b.*\b(?:email|e-?mail|mail|gmail)\b"
    r"|\bopen\s+(?:chrome|browser|gmail|emails?)\b.*\b(?:email|e-?mail|mail|gmail)\b",
    re.IGNORECASE,
)

_EMAIL_ADDR_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


StepKind = Literal["open_app", "open_url", "wait", "type_text", "camera_photo", "draft_email"]


@dataclass(frozen=True, slots=True)
class WorkflowStep:
    """Single safe step inside a multi-step desktop workflow."""

    kind: StepKind
    description: str
    value: str = ""
    window_title: str = ""
    wait_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    """Auditable outcome of a multi-step workflow execution or dry-run preview."""

    matched: bool
    status: Literal["executed", "dry_run", "blocked", "error", "needs_review"]
    summary: str
    steps_log: tuple[str, ...] = field(default_factory=tuple)
    draft_text: str = ""
    total_ms: float = 0.0


def _strip_wrappers(text: str) -> str:
    cleaned = text.strip().rstrip(".!?")
    for _ in range(2):
        cleaned = _POLITE_PREFIX_RE.sub("", cleaned).strip()
    return cleaned


def parse_email_draft(raw_draft: str) -> tuple[str, str]:
    """Extract (subject, body) cleanly from a Gemini email draft."""
    lines = raw_draft.strip().splitlines()
    subject = ""
    body_lines: list[str] = []
    found_subject = False
    for line in lines:
        if not found_subject and line.strip().lower().startswith("subject:"):
            subject = line.split(":", 1)[1].strip()
            found_subject = True
            continue
        body_lines.append(line)
    body = "\n".join(body_lines).strip()
    if not subject:
        subject = "Draft Email"
        body = raw_draft.strip()
    return subject, body


class DesktopWorkflowRunner:
    """Plans and executes safe multi-step Windows workflows (zero AI unless drafting emails)."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        kill_switch: KillSwitch | None = None,
        policy: SafetyPolicyEngine | None = None,
        uia_backend: WindowsUIABackend | None = None,
        input_driver: Win32InputDriver | None = None,
        cloud_model: GeminiCloudAdapter | None = None,
        open_app_fn: Callable[[str], str] = open_app,
        open_url_fn: Callable[[str], str] = open_url_in_user_browser,
        sleep_fn: Callable[[float], None] = time.sleep,
        focus_window_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self._settings = settings
        self._kill_switch = kill_switch
        self._policy = policy or SafetyPolicyEngine(settings, kill_switch=kill_switch)
        self._uia = uia_backend or WindowsUIABackend(
            backend=settings.uia_backend,
            kill_switch=kill_switch,
        )
        self._driver = input_driver
        self._cloud_model = cloud_model
        self._open_app = open_app_fn
        self._open_url = open_url_fn
        self._sleep = sleep_fn
        self._focus_window = focus_window_fn or self._default_focus_window

    def _get_driver(self) -> Win32InputDriver:
        if self._driver is None:
            self._driver = Win32InputDriver()
        return self._driver

    def _default_focus_window(self, title_substring: str) -> bool:
        try:
            desktop = self._uia._get_desktop()  # noqa: SLF001
            win = self._uia._find_window(desktop, window_title=title_substring)  # noqa: SLF001
            win.set_focus()
            return True
        except Exception as exc:
            logger.debug("Could not focus window '%s': %s", title_substring, exc)
            return False

    def plan(self, instruction: str) -> list[WorkflowStep] | None:
        """Return an ordered multi-step plan, or None if instruction is not a workflow."""
        cleaned = _strip_wrappers(instruction)
        if not cleaned:
            return None

        # 1. Open Notepad/Notes and write text (0 API calls)
        m_write = _OPEN_AND_WRITE_RE.match(cleaned)
        if m_write:
            text_to_write = m_write.group("text").strip()
            return [
                WorkflowStep("open_app", "Open Notepad", value="notepad", window_title="Notepad"),
                WorkflowStep("wait", "Wait for Notepad to appear", wait_seconds=1.2),
                WorkflowStep(
                    "type_text",
                    f"Type {len(text_to_write)} characters into Notepad",
                    value=text_to_write,
                    window_title="Notepad",
                ),
            ]

        # 2. Open Camera and take a picture (0 API calls)
        if _OPEN_CAMERA_AND_PHOTO_RE.match(cleaned):
            return [
                WorkflowStep("open_app", "Open Windows Camera", value="camera", window_title="Camera"),
                WorkflowStep("wait", "Wait for Camera preview to load", wait_seconds=2.5),
                WorkflowStep("camera_photo", "Click 'Take photo' in Windows Camera", window_title="Camera"),
            ]

        # 3. Take/click a picture (0 API calls)
        if _TAKE_PHOTO_RE.match(cleaned):
            return [
                WorkflowStep("camera_photo", "Click 'Take photo' in Windows Camera", window_title="Camera"),
            ]

        # 4. Write/draft/open email workflow (1 text-only Gemini call -> Gmail Compose in user's Chrome!)
        if _EMAIL_WORKFLOW_RE.search(cleaned):
            return [
                WorkflowStep(
                    "draft_email",
                    "Draft email text (1 text-only Gemini call, 0 screenshots)",
                    value=cleaned,
                ),
                WorkflowStep(
                    "open_url",
                    "Open pre-filled Gmail Compose in your Chrome (stops before Send)",
                    value="https://mail.google.com",
                ),
            ]

        # 5. Open a single whitelisted app or website/URL (0 API calls)
        m_open = _OPEN_TARGET_RE.match(cleaned)
        if m_open:
            target = m_open.group("target").strip()
            if resolve_app(target) is not None:
                return [WorkflowStep("open_app", f"Open {target}", value=target)]
            url = resolve_site_url(target)
            if url is not None:
                return [WorkflowStep("open_url", f"Open {url} in your Chrome", value=url)]

        return None

    def run(self, instruction: str) -> WorkflowResult:
        """Plan and run (or dry-run preview) a multi-step workflow safely."""
        start = time.perf_counter()
        steps = self.plan(instruction)
        if steps is None:
            return WorkflowResult(matched=False, status="dry_run", summary="")

        if self._kill_switch is not None and self._kill_switch.is_triggered():
            return WorkflowResult(
                matched=True,
                status="blocked",
                summary="Automation halted by emergency kill switch.",
                total_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        # Dry-run by default: show every step cleanly without executing or calling cloud APIs.
        if self._settings.dry_run:
            preview = tuple(
                f"  Step {idx}/{len(steps)}: {step.description}"
                for idx, step in enumerate(steps, start=1)
            )
            return WorkflowResult(
                matched=True,
                status="dry_run",
                summary=f"[DRY RUN] Workflow plan ({len(steps)} step(s)) — pass --execute to run:",
                steps_log=preview,
                total_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        logs: list[str] = []
        draft_text = ""
        compose_url = ""
        needs_review = False

        for idx, step in enumerate(steps, start=1):
            if self._kill_switch is not None and self._kill_switch.is_triggered():
                logs.append(f"  Step {idx}/{len(steps)}: BLOCKED by emergency kill switch")
                return WorkflowResult(
                    matched=True,
                    status="blocked",
                    summary="Workflow stopped by emergency kill switch.",
                    steps_log=tuple(logs),
                    draft_text=draft_text,
                    total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )

            try:
                if step.kind == "open_app":
                    msg = self._open_app(step.value)
                    logs.append(f"  Step {idx}/{len(steps)}: [OK] {msg}")

                elif step.kind == "wait":
                    remaining = step.wait_seconds
                    while remaining > 0:
                        if self._kill_switch is not None:
                            self._kill_switch.ensure_active()
                        slice_sec = min(0.1, remaining)
                        self._sleep(slice_sec)
                        remaining -= slice_sec
                    logs.append(f"  Step {idx}/{len(steps)}: [OK] Waited {step.wait_seconds:.1f}s")

                elif step.kind == "type_text":
                    probe = Action(
                        action_type=ActionType.TYPE_TEXT,
                        target_description=f"Type into {step.window_title or 'active window'}",
                        text=step.value[:200],
                        risk_category=RiskCategory.SAFE,
                        requires_confirmation=False,
                        metadata=ActionMetadata(
                            source_tier=SourceTier.REFLEX,
                            provider="workflow",
                        ),
                    )
                    decision = self._policy.evaluate(probe, user_instruction=instruction)
                    if not decision.allowed:
                        logs.append(f"  Step {idx}/{len(steps)}: [BLOCKED] {decision.blocked_reason}")
                        return WorkflowResult(
                            matched=True,
                            status="blocked",
                            summary=decision.blocked_reason or "Blocked by safety policy.",
                            steps_log=tuple(logs),
                            total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                        )
                    if decision.effective_risk == RiskCategory.DESTRUCTIVE:
                        logs.append(
                            f"  Step {idx}/{len(steps)}: [BLOCKED] Destructive text requires manual review: "
                            + "; ".join(decision.reasons)
                        )
                        return WorkflowResult(
                            matched=True,
                            status="needs_review",
                            summary="Paused before typing potentially destructive text.",
                            steps_log=tuple(logs),
                            total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                        )
                    if step.window_title:
                        focused = self._focus_window(step.window_title)
                        if not focused:
                            logs.append(
                                f"  Step {idx}/{len(steps)}: [ERROR] Could not focus '{step.window_title}'"
                            )
                            return WorkflowResult(
                                matched=True,
                                status="error",
                                summary=f"Stopped: could not focus {step.window_title} before typing.",
                                steps_log=tuple(logs),
                                total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                            )
                        self._sleep(0.2)
                    self._get_driver().type_text(step.value)
                    logs.append(
                        f"  Step {idx}/{len(steps)}: [OK] Typed {len(step.value)} characters into {step.window_title}"
                    )

                elif step.kind == "camera_photo":
                    msg = self._trigger_camera_photo()
                    logs.append(f"  Step {idx}/{len(steps)}: [OK] {msg}")

                elif step.kind == "draft_email":
                    if self._cloud_model is None or self._settings.local_only or not self._settings.cloud_escalation_enabled:
                        logs.append(
                            f"  Step {idx}/{len(steps)}: [SKIPPED] Cloud disabled — opening blank Gmail Compose instead"
                        )
                        compose_url = "https://mail.google.com/mail/?view=cm&fs=1"
                        continue
                    raw = self._cloud_model.answer_reasoning(
                        f"Write a concise ready-to-send email for this request. "
                        f"Start line 1 with 'Subject: ...' then blank line then body.\nRequest: {step.value}",
                        frame=None,
                        use_heavy_model=False,
                    )
                    draft_text = raw
                    subject, body = parse_email_draft(raw)
                    addr_match = _EMAIL_ADDR_RE.search(step.value)
                    compose_url = build_gmail_compose_url(
                        subject=subject,
                        body=body,
                        to=addr_match.group(0) if addr_match else "",
                    )
                    logs.append(f"  Step {idx}/{len(steps)}: [OK] Drafted email (1 text-only Gemini call)")
                    needs_review = True

                elif step.kind == "open_url":
                    target_url = compose_url or step.value
                    msg = self._open_url(target_url)
                    logs.append(f"  Step {idx}/{len(steps)}: [OK] {msg}")

            except (EmergencyStopError, AppLaunchError, GeminiError, Exception) as exc:
                logs.append(f"  Step {idx}/{len(steps)}: [ERROR] {exc}")
                return WorkflowResult(
                    matched=True,
                    status="error",
                    summary=f"Workflow stopped at step {idx}/{len(steps)}: {exc}",
                    steps_log=tuple(logs),
                    draft_text=draft_text,
                    total_ms=round((time.perf_counter() - start) * 1000.0, 2),
                )

        if needs_review:
            return WorkflowResult(
                matched=True,
                status="needs_review",
                summary=(
                    "Gmail Compose is open and pre-filled in your Chrome. "
                    "Review the recipient, subject, and body, then click Send yourself."
                ),
                steps_log=tuple(logs),
                draft_text=draft_text,
                total_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        return WorkflowResult(
            matched=True,
            status="executed",
            summary=f"Completed {len(steps)} step(s).",
            steps_log=tuple(logs),
            draft_text=draft_text,
            total_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    def _trigger_camera_photo(self) -> str:
        # First try native UIA Invoke on Windows Camera's "Take photo" button.
        action = Action(
            action_type=ActionType.CLICK,
            target_description="Take photo button in Windows Camera",
            target=StructuredTarget(role="Button", name="Take photo", window_title="Camera"),
            risk_category=RiskCategory.SAFE,
            requires_confirmation=False,
            metadata=ActionMetadata(source_tier=SourceTier.REFLEX, provider="workflow"),
        )
        res = self._uia.execute(action)
        if res.success:
            return "Clicked 'Take photo' via Windows UI Automation"

        # Fallback: focus Camera window and press Space (Windows Camera shutter shortcut).
        if not self._focus_window("Camera"):
            raise RuntimeError(
                "Windows Camera is not open yet. Say 'open camera and take a picture' first."
            )
        self._sleep(0.2)
        self._get_driver().press_key("space")
        return "Focused Camera window and pressed Space to take photo"
