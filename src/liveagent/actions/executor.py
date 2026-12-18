"""Safe Action executor translating validated Action contracts to OS inputs."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from liveagent.actions.coordinates import normalized_to_screen_pixels
from liveagent.actions.schema import Action, ActionType, CoordinateSpace, ScreenDimensions
from liveagent.actions.validator import ActionValidationError, ActionValidator
from liveagent.interfaces.backend import ExecutionResult, InputDriver, ScreenCapturer
from liveagent.safety.kill_switch import EmergencyStopError, KillSwitch

logger = logging.getLogger(__name__)


class ActionExecutor:
    """Executes validated Actions via an InputDriver while respecting KillSwitch."""

    def __init__(
        self,
        driver: InputDriver,
        *,
        validator: ActionValidator | None = None,
        capturer: ScreenCapturer | None = None,
        kill_switch: KillSwitch | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._driver = driver
        self._validator = validator or ActionValidator()
        self._capturer = capturer
        self._kill_switch = kill_switch
        self._sleep = sleep_fn

    def execute(self, action: Action) -> ExecutionResult:
        """Validate and execute one Action, returning an explicit ExecutionResult."""
        start = time.perf_counter()

        try:
            if self._kill_switch is not None:
                self._kill_switch.ensure_active()
            self._validator.validate(action)
            message = self._dispatch(action)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.info(
                "Executed %s (%s) in %.2f ms",
                action.action_type.value,
                action.action_id,
                latency_ms,
            )
            return ExecutionResult(
                success=True,
                action_id=action.action_id,
                action_type=action.action_type,
                executed=True,
                dry_run=False,
                message=message,
                latency_ms=latency_ms,
                backend_used="pixel",
            )
        except EmergencyStopError as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return ExecutionResult(
                success=False,
                action_id=action.action_id,
                action_type=action.action_type,
                executed=False,
                dry_run=False,
                message="Execution aborted by emergency kill switch",
                latency_ms=latency_ms,
                error=str(exc),
                backend_used="pixel",
            )
        except (ActionValidationError, Exception) as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.error("Execution failed for %s: %s", action.action_type.value, exc)
            return ExecutionResult(
                success=False,
                action_id=action.action_id,
                action_type=action.action_type,
                executed=False,
                dry_run=False,
                message=f"Execution failed: {exc}",
                latency_ms=latency_ms,
                error=str(exc),
                backend_used="pixel",
            )

    def _resolve_dimensions(self, action: Action) -> ScreenDimensions:
        if action.screen_dimensions is not None:
            return action.screen_dimensions
        if self._capturer is not None:
            monitor_idx = (
                0
                if action.coordinate_space == CoordinateSpace.DESKTOP
                else (1 if action.monitor_id is None else action.monitor_id)
            )
            frame = self._capturer.capture(monitor_id=monitor_idx)
            return frame.dimensions
        raise ActionValidationError(
            "Pointer action requires screen_dimensions or a ScreenCapturer to resolve monitor bounds"
        )

    def _dispatch(self, action: Action) -> str:
        kind = action.action_type

        if kind in {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.MOVE}:
            assert action.x is not None and action.y is not None
            dims = self._resolve_dimensions(action)
            px, py = normalized_to_screen_pixels(action.x, action.y, dims)
            if kind == ActionType.MOVE:
                self._driver.move(px, py)
                return f"Moved pointer to ({px}, {py})"
            double = kind == ActionType.DOUBLE_CLICK
            self._driver.click(px, py, double=double, modifiers=action.modifiers)
            label = "Double-clicked" if double else "Clicked"
            return f"{label} at ({px}, {py})"

        if kind == ActionType.SCROLL:
            px: int | None = None
            py: int | None = None
            if action.x is not None and action.y is not None:
                dims = self._resolve_dimensions(action)
                px, py = normalized_to_screen_pixels(action.x, action.y, dims)
            self._driver.scroll(action.scroll_dx, action.scroll_dy, x_px=px, y_px=py)
            return f"Scrolled dx={action.scroll_dx}, dy={action.scroll_dy}"

        if kind == ActionType.PRESS_KEY:
            assert action.key is not None
            self._driver.press_key(action.key, modifiers=action.modifiers)
            return f"Pressed key '{action.key}'"

        if kind == ActionType.HOTKEY:
            self._driver.hotkey(action.keys)
            return f"Pressed hotkey {'+'.join(action.keys)}"

        if kind == ActionType.TYPE_TEXT:
            assert action.text is not None
            self._driver.type_text(action.text)
            return f"Typed {len(action.text)} characters"

        if kind == ActionType.WAIT:
            assert action.wait_seconds is not None
            if action.wait_seconds > action.timeout_seconds:
                raise TimeoutError(
                    f"WAIT duration {action.wait_seconds:.2f}s exceeds action timeout "
                    f"{action.timeout_seconds:.2f}s"
                )
            deadline = time.monotonic() + action.timeout_seconds
            remaining = action.wait_seconds
            while remaining > 0:
                if self._kill_switch is not None:
                    self._kill_switch.ensure_active()
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"WAIT exceeded action timeout of {action.timeout_seconds:.2f}s"
                    )
                slice_sec = min(0.05, remaining)
                self._sleep(slice_sec)
                remaining -= slice_sec
            return f"Waited {action.wait_seconds:.2f}s"

        if kind == ActionType.SCREENSHOT:
            if self._capturer is None:
                raise RuntimeError("SCREENSHOT action requires a configured ScreenCapturer")
            monitor_idx = 1 if action.monitor_id is None else action.monitor_id
            frame = self._capturer.capture(monitor_id=monitor_idx)
            return (
                f"Captured monitor {frame.monitor_id} in memory "
                f"({frame.image_width}x{frame.image_height}, {frame.byte_size} bytes)"
            )

        raise ActionValidationError(f"Unsupported action type: {kind}")  # pragma: no cover
