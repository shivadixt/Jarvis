"""Windows UI Automation / pywinauto backend (Layer 2 OS accessibility tier)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import logging
import sys
import time
from collections.abc import Callable
from typing import Any, Literal

from liveagent.actions.schema import Action, ActionType, StructuredTarget
from liveagent.actions.validator import ActionValidationError, ActionValidator
from liveagent.interfaces.backend import BackendKind, ControlElement, ControlSnapshot, ExecutionResult
from liveagent.safety.kill_switch import EmergencyStopError, KillSwitch

logger = logging.getLogger(__name__)

# Escape characters interpreted as special modifiers/groups by pywinauto.keyboard.send_keys.
_PYWINAUTO_SPECIAL_CHARS = frozenset({"{", "}", "+", "^", "%", "~", "(", ")"})

_PYWINAUTO_KEY_MAP: dict[str, str] = {
    "ctrl": "^",
    "alt": "%",
    "shift": "+",
    "win": "{LWIN}",
    "enter": "{ENTER}",
    "return": "{ENTER}",
    "tab": "{TAB}",
    "escape": "{ESC}",
    "esc": "{ESC}",
    "space": "{SPACE}",
    "backspace": "{BACKSPACE}",
    "delete": "{DELETE}",
    "insert": "{INSERT}",
    "home": "{HOME}",
    "end": "{END}",
    "page_up": "{PGUP}",
    "page_down": "{PGDN}",
    "up": "{UP}",
    "down": "{DOWN}",
    "left": "{LEFT}",
    "right": "{RIGHT}",
    "caps_lock": "{CAPSLOCK}",
    "pause": "{PAUSE}",
    "print_screen": "{PRTSC}",
    "volume_mute": "{VK_VOLUME_MUTE}",
    "volume_up": "{VK_VOLUME_UP}",
    "volume_down": "{VK_VOLUME_DOWN}",
    **{f"f{n}": f"{{F{n}}}" for n in range(1, 13)},
}


def escape_pywinauto_text(text: str) -> str:
    """Escape text so pywinauto type_keys never interprets user strings as hotkeys."""
    parts: list[str] = []
    for ch in text:
        if ch in _PYWINAUTO_SPECIAL_CHARS:
            parts.append("{" + ch + "}")
        else:
            parts.append(ch)
    return "".join(parts)


def to_pywinauto_key_sequence(keys: list[str], *, modifiers: list[str] | None = None) -> str:
    """Convert canonical Action key/modifier names into a pywinauto key sequence."""
    mods = modifiers or []
    prefix = "".join(_PYWINAUTO_KEY_MAP.get(m, "") for m in mods)
    body_parts: list[str] = []
    held_mods: list[str] = []
    for idx, key in enumerate(keys):
        lowered = key.lower()
        if idx < len(keys) - 1 and lowered in {"ctrl", "alt", "shift"}:
            held_mods.append(_PYWINAUTO_KEY_MAP[lowered])
        else:
            body_parts.append(_PYWINAUTO_KEY_MAP.get(lowered, lowered))
    combined = prefix + "".join(held_mods) + "".join(body_parts)
    return combined


def _get_foreground_hwnd() -> int | None:
    if sys.platform != "win32":
        return None
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = w.HWND
    hwnd = user32.GetForegroundWindow()
    return int(hwnd) if hwnd else None


def _read_rect_bounds(wrapper: Any) -> tuple[int, int, int, int] | None:
    try:
        rect = wrapper.rectangle()
        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
    except Exception:
        return None


def _safe_element_info(wrapper: Any, window_title: str) -> ControlElement | None:
    try:
        info = wrapper.element_info
        role = str(getattr(info, "control_type", "") or getattr(info, "class_name", "") or "unknown")
        name = str(wrapper.window_text() or getattr(info, "name", "") or "").strip()
        auto_id = str(getattr(info, "automation_id", "") or "").strip()
        if not name and not auto_id and role.lower() in {"pane", "group", "custom"}:
            return None
        enabled = bool(wrapper.is_enabled()) if hasattr(wrapper, "is_enabled") else True
        return ControlElement(
            backend="uia",
            role=role,
            name=name,
            automation_id=auto_id,
            window_title=window_title,
            enabled=enabled,
            bounds=_read_rect_bounds(wrapper),
        )
    except Exception:
        return None


class WindowsUIABackend:
    """Microsoft UI Automation (primary) and Win32 control backend via pywinauto."""

    def __init__(
        self,
        *,
        backend: Literal["uia", "win32"] = "uia",
        validator: ActionValidator | None = None,
        kill_switch: KillSwitch | None = None,
        desktop_factory: Callable[[str], Any] | None = None,
        foreground_hwnd_fn: Callable[[], int | None] | None = None,
    ) -> None:
        self._backend: Literal["uia", "win32"] = backend
        self._validator = validator or ActionValidator()
        self._kill_switch = kill_switch
        self._desktop_factory = desktop_factory
        self._foreground_hwnd = foreground_hwnd_fn or _get_foreground_hwnd

    @property
    def kind(self) -> BackendKind:
        return "uia"

    def is_available(self) -> bool:
        return sys.platform == "win32" or self._desktop_factory is not None

    def can_handle(self, action: Action) -> bool:
        if not self.is_available():
            return False
        if action.action_type in {ActionType.WAIT, ActionType.SCREENSHOT}:
            return False
        # Only take priority over pixel fallback when a structured control target is present.
        return action.target is not None

    def _get_desktop(self, backend: str | None = None) -> Any:
        chosen = backend or self._backend
        if self._desktop_factory is not None:
            return self._desktop_factory(chosen)
        from pywinauto import Desktop

        return Desktop(backend=chosen)

    def _find_window(self, desktop: Any, target: StructuredTarget | None = None, *, window_title: str | None = None) -> Any:
        title_filter = window_title or (target.window_title if target else None)
        if title_filter:
            lowered = title_filter.lower()
            for win in desktop.windows():
                try:
                    w_title = str(win.window_text() or "")
                except Exception:
                    continue
                if lowered in w_title.lower():
                    return win
            raise LookupError(f"No window matching title '{title_filter}'")

        hwnd = self._foreground_hwnd()
        if hwnd:
            return desktop.window(handle=hwnd)

        windows = desktop.windows()
        if not windows:
            raise LookupError("No accessible desktop windows found")
        return windows[0]

    def _find_control(self, window: Any, target: StructuredTarget) -> Any:
        descendants = window.descendants()
        matches: list[Any] = []
        want_role = target.role.lower() if target.role else None
        want_name = (target.name or target.label or target.text or "").lower()
        want_id = target.automation_id.lower() if target.automation_id else None

        for ctrl in descendants:
            try:
                info = ctrl.element_info
                c_role = str(getattr(info, "control_type", "") or getattr(info, "class_name", "") or "").lower()
                c_name = str(ctrl.window_text() or getattr(info, "name", "") or "").strip()
                c_id = str(getattr(info, "automation_id", "") or "").strip()
            except Exception:
                continue

            if want_id and c_id.lower() != want_id:
                continue
            if want_role and c_role != want_role:
                continue
            if want_name:
                lowered_name = c_name.lower()
                if target.exact:
                    if lowered_name != want_name:
                        continue
                elif want_name not in lowered_name:
                    continue
            matches.append(ctrl)
            if len(matches) > target.index:
                return matches[target.index]

        raise LookupError(
            f"UIA control not found (role={target.role!r}, name={target.name!r}, "
            f"automation_id={target.automation_id!r}, index={target.index})"
        )

    def discover_controls(
        self,
        *,
        window_title: str | None = None,
        max_elements: int = 100,
    ) -> ControlSnapshot:
        """Enumerate up to max_elements accessible controls in the target/foreground window."""
        start = time.perf_counter()
        if not self.is_available():
            return ControlSnapshot(
                backend="uia",
                context_title="",
                elements=(),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        try:
            desktop = self._get_desktop()
            win = self._find_window(desktop, window_title=window_title)
            title = str(win.window_text() or "")
            elements: list[ControlElement] = []
            truncated = False
            for ctrl in win.descendants():
                el = _safe_element_info(ctrl, title)
                if el is None:
                    continue
                elements.append(el)
                if len(elements) >= max_elements:
                    truncated = True
                    break
            return ControlSnapshot(
                backend="uia",
                context_title=title,
                elements=tuple(elements),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                truncated=truncated,
            )
        except Exception as exc:
            logger.debug("UIA control discovery unavailable or limited: %s", exc)
            return ControlSnapshot(
                backend="uia",
                context_title=window_title or "",
                elements=(),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

    def execute(self, action: Action) -> ExecutionResult:
        """Execute a validated Action via UIA control patterns (fallback-safe on lookup failure)."""
        start = time.perf_counter()
        dispatched = False

        try:
            if self._kill_switch is not None:
                self._kill_switch.ensure_active()
            self._validator.validate(action)

            if action.target is None:
                return self._unhandled(action, start, "No structured target provided for UIA backend")

            desktop = self._get_desktop()
            win = self._find_window(desktop, action.target)
            control = self._find_control(win, action.target)
            kind = action.action_type

            if kind == ActionType.CLICK:
                if not action.modifiers and callable(getattr(control, "invoke", None)):
                    dispatched = True
                    control.invoke()
                    msg = f"Invoked UIA control: {action.target_description}"
                else:
                    dispatched = True
                    control.click_input()
                    msg = f"Clicked UIA control: {action.target_description}"

            elif kind == ActionType.DOUBLE_CLICK:
                dispatched = True
                control.double_click_input()
                msg = f"Double-clicked UIA control: {action.target_description}"

            elif kind == ActionType.MOVE:
                dispatched = True
                control.set_focus()
                msg = f"Focused UIA control: {action.target_description}"

            elif kind == ActionType.TYPE_TEXT:
                assert action.text is not None
                if callable(getattr(control, "set_edit_text", None)):
                    dispatched = True
                    control.set_edit_text(action.text)
                    msg = f"Set text ({len(action.text)} chars) on UIA control"
                else:
                    dispatched = True
                    safe_text = escape_pywinauto_text(action.text)
                    control.type_keys(safe_text, with_spaces=True, set_foreground=True)
                    msg = f"Typed {len(action.text)} escaped chars into UIA control"

            elif kind == ActionType.PRESS_KEY:
                assert action.key is not None
                seq = to_pywinauto_key_sequence([action.key], modifiers=action.modifiers)
                dispatched = True
                control.type_keys(seq, set_foreground=True)
                msg = f"Sent key '{action.key}' to UIA control"

            elif kind == ActionType.HOTKEY:
                seq = to_pywinauto_key_sequence(action.keys)
                dispatched = True
                control.type_keys(seq, set_foreground=True)
                msg = f"Sent hotkey {'+'.join(action.keys)} to UIA control"

            elif kind == ActionType.SCROLL:
                if callable(getattr(control, "wheel_scroll", None)):
                    dispatched = True
                    control.wheel_scroll(wheel_dist=action.scroll_dy)
                    msg = f"Scrolled UIA control dy={action.scroll_dy}"
                else:
                    return self._unhandled(action, start, "UIA control does not expose wheel_scroll")

            else:
                return self._unhandled(action, start, f"Action type {kind.value} not handled by UIA backend")

            return ExecutionResult(
                success=True,
                action_id=action.action_id,
                action_type=action.action_type,
                executed=True,
                dry_run=False,
                message=msg,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                backend_used="uia",
            )
        except EmergencyStopError as exc:
            return self._failed(action, start, False, "Execution aborted by emergency kill switch", str(exc))
        except (LookupError, ActionValidationError) as exc:
            return self._unhandled(action, start, str(exc))
        except Exception as exc:
            logger.warning("UIA execution failed (dispatched=%s): %s", dispatched, exc)
            return self._failed(action, start, dispatched, f"UIA execution failed: {exc}", str(exc))

    def _unhandled(self, action: Action, start: float, reason: str) -> ExecutionResult:
        return ExecutionResult(
            success=False,
            action_id=action.action_id,
            action_type=action.action_type,
            executed=False,
            dry_run=False,
            message=reason,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            error=reason,
            backend_used="uia",
        )

    def _failed(
        self,
        action: Action,
        start: float,
        executed: bool,
        message: str,
        error: str,
    ) -> ExecutionResult:
        return ExecutionResult(
            success=False,
            action_id=action.action_id,
            action_type=action.action_type,
            executed=executed,
            dry_run=False,
            message=message,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            error=error,
            backend_used="uia",
        )
