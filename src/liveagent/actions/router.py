"""Unified action backend router enforcing Browser -> OS Accessibility -> Pixel priority."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from liveagent.actions.schema import Action
from liveagent.actions.validator import ActionValidationError, ActionValidator
from liveagent.interfaces.backend import (
    ActionBackend,
    ControlSnapshot,
    ExecutionResult,
    StructuredActionBackend,
)
from liveagent.safety.kill_switch import EmergencyStopError, KillSwitch

logger = logging.getLogger(__name__)


class UnifiedBackendRouter:
    """Routes validated Actions in strict priority order: Browser -> UIA -> Pixel fallback."""

    def __init__(
        self,
        *,
        structured_backends: Sequence[StructuredActionBackend] = (),
        pixel_backend: ActionBackend | None = None,
        validator: ActionValidator | None = None,
        kill_switch: KillSwitch | None = None,
    ) -> None:
        self._structured = tuple(structured_backends)
        self._pixel = pixel_backend
        self._validator = validator or ActionValidator()
        self._kill_switch = kill_switch

    def discover_controls(
        self,
        *,
        window_title: str | None = None,
        max_elements: int = 100,
    ) -> list[ControlSnapshot]:
        """Collect control snapshots from available structured backends in priority order."""
        snapshots: list[ControlSnapshot] = []
        for backend in self._structured:
            if not backend.is_available():
                continue
            try:
                snap = backend.discover_controls(
                    window_title=window_title,
                    max_elements=max_elements,
                )
                snapshots.append(snap)
            except Exception as exc:
                logger.debug("Control discovery skipped for backend '%s': %s", backend.kind, exc)
        return snapshots

    def execute(self, action: Action) -> ExecutionResult:
        """Execute action via first capable structured backend, falling back safely if unhandled."""
        try:
            if self._kill_switch is not None:
                self._kill_switch.ensure_active()
            self._validator.validate(action)
        except (EmergencyStopError, ActionValidationError) as exc:
            return ExecutionResult(
                success=False,
                action_id=action.action_id,
                action_type=action.action_type,
                executed=False,
                dry_run=False,
                message=str(exc),
                error=str(exc),
                backend_used="router",
            )

        last_failure: ExecutionResult | None = None

        for backend in self._structured:
            if self._kill_switch is not None and self._kill_switch.is_triggered():
                return ExecutionResult(
                    success=False,
                    action_id=action.action_id,
                    action_type=action.action_type,
                    executed=False,
                    dry_run=False,
                    message="Execution aborted by emergency kill switch",
                    error=self._kill_switch.reason or "Emergency stop active",
                    backend_used="router",
                )
            if not backend.is_available() or not backend.can_handle(action):
                continue

            result = backend.execute(action)
            if result.success:
                return result
            # Never fall back after an action was already dispatched (avoid duplicate side effects).
            if result.executed:
                logger.warning(
                    "Stopping fallback because backend '%s' already dispatched action %s",
                    backend.kind,
                    action.action_id,
                )
                return result
            logger.info(
                "Backend '%s' could not handle %s (%s); trying next backend",
                backend.kind,
                action.action_type.value,
                result.message,
            )
            last_failure = result

        # Pixel fallback is permitted only when coordinates exist or no structured target is mandatory.
        if self._pixel is not None and self._can_use_pixel_fallback(action):
            if self._kill_switch is not None and self._kill_switch.is_triggered():
                return ExecutionResult(
                    success=False,
                    action_id=action.action_id,
                    action_type=action.action_type,
                    executed=False,
                    dry_run=False,
                    message="Execution aborted by emergency kill switch",
                    error=self._kill_switch.reason or "Emergency stop active",
                    backend_used="router",
                )
            return self._pixel.execute(action)

        detail = (
            last_failure.message
            if last_failure is not None
            else "No structured backend matched and pixel fallback is unavailable"
        )
        return ExecutionResult(
            success=False,
            action_id=action.action_id,
            action_type=action.action_type,
            executed=False,
            dry_run=False,
            message=detail,
            error=detail,
            backend_used="router",
        )

    @staticmethod
    def _can_use_pixel_fallback(action: Action) -> bool:
        kind = action.action_type.value
        if kind in {"CLICK", "DOUBLE_CLICK", "MOVE"}:
            return action.x is not None and action.y is not None
        # Do not blindly type/send keys to an unrelated focused window if a targeted control wasn't found.
        if kind in {"TYPE_TEXT", "PRESS_KEY", "HOTKEY", "SCROLL"} and action.target is not None:
            return action.x is not None and action.y is not None
        return True
