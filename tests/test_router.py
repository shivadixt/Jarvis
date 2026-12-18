"""Focused tests for UnifiedBackendRouter priority, safety guards, and lazy imports."""

from __future__ import annotations

import subprocess
import sys

import pytest

from liveagent.actions import (
    Action,
    ActionMetadata,
    ActionType,
    ActionValidationError,
    ActionValidator,
    RiskCategory,
    SourceTier,
    StructuredTarget,
    UnifiedBackendRouter,
)
from liveagent.cli import main as cli_main
from liveagent.config import AppSettings
from liveagent.interfaces import BackendKind, ControlSnapshot, ExecutionResult
from liveagent.safety import ConsoleConfirmationProvider, SafetyPolicyEngine


def _meta() -> ActionMetadata:
    return ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="test")


class _StubStructured:
    def __init__(self, kind: BackendKind, result: ExecutionResult, *, available: bool = True, handle: bool = True) -> None:
        self._kind = kind
        self._result = result
        self._available = available
        self._handle = handle
        self.called = False

    @property
    def kind(self) -> BackendKind:
        return self._kind

    def is_available(self) -> bool:
        return self._available

    def can_handle(self, action: Action) -> bool:
        return self._handle

    def discover_controls(self, *, window_title: str | None = None, max_elements: int = 100) -> ControlSnapshot:
        return ControlSnapshot(backend=self._kind, context_title="stub", elements=())

    def execute(self, action: Action) -> ExecutionResult:
        self.called = True
        return self._result


class _StubPixel:
    def __init__(self) -> None:
        self.called = False

    def execute(self, action: Action) -> ExecutionResult:
        self.called = True
        return ExecutionResult(
            success=True,
            action_id=action.action_id,
            action_type=action.action_type,
            executed=True,
            dry_run=False,
            message="pixel clicked",
            backend_used="pixel",
        )


def _ok(kind: BackendKind) -> ExecutionResult:
    return ExecutionResult(True, "1", ActionType.CLICK, True, False, f"{kind} ok", backend_used=kind)


def _miss(kind: BackendKind) -> ExecutionResult:
    return ExecutionResult(False, "1", ActionType.CLICK, False, False, f"{kind} not found", backend_used=kind)


def _dispatched_fail(kind: BackendKind) -> ExecutionResult:
    return ExecutionResult(False, "1", ActionType.CLICK, True, False, f"{kind} failed after click", backend_used=kind)


def test_router_enforces_browser_then_uia_then_pixel_priority() -> None:
    action = Action(
        action_type=ActionType.CLICK,
        target_description="Submit",
        target=StructuredTarget(role="button", name="Submit"),
        x=500,
        y=500,
        metadata=_meta(),
    )

    # 1. Browser succeeds -> UIA and Pixel skipped
    b1 = _StubStructured("browser", _ok("browser"))
    u1 = _StubStructured("uia", _ok("uia"))
    p1 = _StubPixel()
    res1 = UnifiedBackendRouter(structured_backends=[b1, u1], pixel_backend=p1).execute(action)
    assert res1.backend_used == "browser"
    assert b1.called and not u1.called and not p1.called

    # 2. Browser misses (executed=False) -> UIA succeeds -> Pixel skipped
    b2 = _StubStructured("browser", _miss("browser"))
    u2 = _StubStructured("uia", _ok("uia"))
    p2 = _StubPixel()
    res2 = UnifiedBackendRouter(structured_backends=[b2, u2], pixel_backend=p2).execute(action)
    assert res2.backend_used == "uia"
    assert b2.called and u2.called and not p2.called

    # 3. Both miss -> Pixel fallback runs when coordinates exist
    b3 = _StubStructured("browser", _miss("browser"))
    u3 = _StubStructured("uia", _miss("uia"))
    p3 = _StubPixel()
    res3 = UnifiedBackendRouter(structured_backends=[b3, u3], pixel_backend=p3).execute(action)
    assert res3.backend_used == "pixel"
    assert b3.called and u3.called and p3.called

    # 4. Browser already dispatched (executed=True, success=False) -> MUST NOT retry on UIA or Pixel
    b4 = _StubStructured("browser", _dispatched_fail("browser"))
    u4 = _StubStructured("uia", _ok("uia"))
    p4 = _StubPixel()
    res4 = UnifiedBackendRouter(structured_backends=[b4, u4], pixel_backend=p4).execute(action)
    assert res4.success is False
    assert res4.backend_used == "browser"
    assert b4.called and not u4.called and not p4.called


def test_router_blocks_blind_pixel_type_text_when_targeted_control_missing() -> None:
    targeted_type = Action(
        action_type=ActionType.TYPE_TEXT,
        target_description="Email field",
        target=StructuredTarget(label="Email"),
        text="secret@example.com",
        metadata=_meta(),
    )
    b = _StubStructured("browser", _miss("browser"))
    u = _StubStructured("uia", _miss("uia"))
    p = _StubPixel()
    res = UnifiedBackendRouter(structured_backends=[b, u], pixel_backend=p).execute(targeted_type)
    assert res.success is False
    assert p.called is False


def test_structured_target_validation_policy_and_confirmation() -> None:
    validator = ActionValidator()
    bad_css = Action(
        action_type=ActionType.CLICK,
        target_description="Bad selector",
        target=StructuredTarget(css_selector="javascript:alert(1)"),
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="unsafe"):
        validator.validate(bad_css)

    wait_with_target = Action(
        action_type=ActionType.WAIT,
        target_description="Bad wait",
        wait_seconds=1.0,
        target=StructuredTarget(role="button", name="OK"),
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="not supported"):
        validator.validate(wait_with_target)

    # Policy must catch destructive label inside StructuredTarget even with generic description
    policy = SafetyPolicyEngine(AppSettings(dry_run=False, require_confirmation=False))
    spoofed = Action(
        action_type=ActionType.CLICK,
        target_description="Click button",
        target=StructuredTarget(role="button", name="Delete Account"),
        risk_category=RiskCategory.SAFE,
        requires_confirmation=False,
        metadata=_meta(),
    )
    decision = policy.evaluate(spoofed)
    assert decision.effective_risk == RiskCategory.DESTRUCTIVE
    assert decision.requires_confirmation is True

    seen_prompts: list[str] = []

    def fake_in(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "no"

    ConsoleConfirmationProvider(fake_in).confirm(spoofed, "Destructive")
    assert "Locator: role='button', name='Delete Account'" in seen_prompts[0]


def test_reflex_stays_isolated_from_layer2_and_cli_flags_work(capsys: pytest.CaptureFixture[str]) -> None:
    probe = "\n".join([
        "import sys",
        "from liveagent.reflex import ReflexMatcher",
        "assert ReflexMatcher().match('open a new tab') is not None",
        "for mod in ('httpx', 'mss', 'playwright', 'pywinauto'):",
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'",
    ])
    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr

    assert cli_main(["--status"]) == 0
    status_out = capsys.readouterr().out
    assert "Structured" in status_out
    assert "Browser CDP" in status_out

    assert cli_main(["--controls", "--no-structured"]) == 0
    assert "No accessible control snapshots" in capsys.readouterr().out
