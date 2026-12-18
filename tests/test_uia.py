"""Focused tests for WindowsUIABackend (pywinauto) and key escaping safety."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from liveagent.accessibility import (
    WindowsUIABackend,
    escape_pywinauto_text,
    to_pywinauto_key_sequence,
)
from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    SourceTier,
    StructuredTarget,
)
from liveagent.safety.kill_switch import KillSwitch


def _meta() -> ActionMetadata:
    return ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="test")


@dataclass
class _FakeInfo:
    control_type: str
    automation_id: str = ""
    name: str = ""


class _FakeRect:
    def __init__(self, left: int, top: int, right: int, bottom: int) -> None:
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom


class _FakeControl:
    def __init__(self, role: str, text: str, auto_id: str = "", *, can_invoke: bool = True, can_set: bool = False) -> None:
        self.element_info = _FakeInfo(control_type=role, automation_id=auto_id, name=text)
        self._text = text
        self.calls: list[tuple[str, Any]] = []
        if can_invoke:
            self.invoke = lambda: self.calls.append(("invoke", None))
        if can_set:
            self.set_edit_text = lambda val: self.calls.append(("set_edit_text", val))

    def window_text(self) -> str:
        return self._text

    def is_enabled(self) -> bool:
        return True

    def rectangle(self) -> _FakeRect:
        return _FakeRect(10, 20, 110, 60)

    def click_input(self) -> None:
        self.calls.append(("click_input", None))

    def type_keys(self, keys: str, **kwargs: Any) -> None:
        self.calls.append(("type_keys", (keys, kwargs)))


class _FakeWindow:
    def __init__(self, title: str, controls: list[_FakeControl]) -> None:
        self._title = title
        self._controls = controls

    def window_text(self) -> str:
        return self._title

    def descendants(self) -> list[_FakeControl]:
        return self._controls


class _FakeDesktop:
    def __init__(self, windows: list[_FakeWindow]) -> None:
        self._windows = windows

    def windows(self) -> list[_FakeWindow]:
        return self._windows

    def window(self, handle: int) -> _FakeWindow:
        return self._windows[0]


def test_pywinauto_text_escaping_prevents_hotkey_injection() -> None:
    assert escape_pywinauto_text("%{F4}") == "{%}{{}F4{}}"
    assert escape_pywinauto_text("^c+v~()") == "{^}c{+}v{~}{(}{)}"
    assert to_pywinauto_key_sequence(["ctrl", "shift", "t"]) == "^+t"
    assert to_pywinauto_key_sequence(["enter"], modifiers=["ctrl"]) == "^{ENTER}"


def test_uia_backend_discovers_invokes_sets_text_and_fails_safely() -> None:
    ok_btn = _FakeControl("Button", "Save", auto_id="btnSave", can_invoke=True)
    edit = _FakeControl("Edit", "Document", auto_id="txtMain", can_invoke=False, can_set=True)
    raw_edit = _FakeControl("Document", "Notes", auto_id="notesArea", can_invoke=False, can_set=False)
    win = _FakeWindow("Untitled - Notepad", [ok_btn, edit, raw_edit])
    desktop = _FakeDesktop([win])

    ks = KillSwitch()
    backend = WindowsUIABackend(
        desktop_factory=lambda _: desktop,
        foreground_hwnd_fn=lambda: 1234,
        kill_switch=ks,
    )

    snap = backend.discover_controls(window_title="Notepad", max_elements=2)
    assert snap.backend == "uia"
    assert snap.truncated is True
    assert len(snap.elements) == 2
    assert snap.elements[0].automation_id == "btnSave"

    # CLICK prefers invoke() pattern over cursor click_input()
    r_click = backend.execute(
        Action(
            action_type=ActionType.CLICK,
            target_description="Save button",
            target=StructuredTarget(role="Button", name="Save", window_title="Notepad"),
            metadata=_meta(),
        )
    )
    assert r_click.success is True
    assert r_click.backend_used == "uia"
    assert ok_btn.calls == [("invoke", None)]

    # TYPE_TEXT prefers atomic set_edit_text()
    r_set = backend.execute(
        Action(
            action_type=ActionType.TYPE_TEXT,
            target_description="Editor",
            target=StructuredTarget(automation_id="txtMain", window_title="Notepad"),
            text="hello world",
            metadata=_meta(),
        )
    )
    assert r_set.success is True
    assert edit.calls == [("set_edit_text", "hello world")]

    # Fallback type_keys escapes special pywinauto tokens
    r_type = backend.execute(
        Action(
            action_type=ActionType.TYPE_TEXT,
            target_description="Notes",
            target=StructuredTarget(automation_id="notesArea", window_title="Notepad"),
            text="%{F4}",
            metadata=_meta(),
        )
    )
    assert r_type.success is True
    assert raw_edit.calls[0][1][0] == "{%}{{}F4{}}"

    # Missing control returns executed=False so router can fall back safely
    r_miss = backend.execute(
        Action(
            action_type=ActionType.CLICK,
            target_description="Missing",
            target=StructuredTarget(role="Button", name="DoesNotExist", window_title="Notepad"),
            metadata=_meta(),
        )
    )
    assert r_miss.success is False
    assert r_miss.executed is False

    # Kill switch halts before dispatch
    ks.trigger("stop")
    r_stop = backend.execute(
        Action(
            action_type=ActionType.CLICK,
            target_description="Save",
            target=StructuredTarget(role="Button", name="Save", window_title="Notepad"),
            metadata=_meta(),
        )
    )
    assert r_stop.success is False
    assert r_stop.executed is False


def test_live_windows_uia_discovery_smoke() -> None:
    """Real Windows 11 UIA discovery must return a valid ControlSnapshot without crashing."""
    backend = WindowsUIABackend(backend="uia")
    snap = backend.discover_controls(max_elements=10)
    assert snap.backend == "uia"
    assert len(snap.elements) <= 10
