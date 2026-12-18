"""Focused tests for Zero-AI Reflex matching and Win32 SendInput packet building."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from liveagent.actions.schema import ActionType, SourceTier
from liveagent.actions.win32_input import (
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_UNICODE,
    MOUSEEVENTF_ABSOLUTE,
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MOVE,
    MOUSEEVENTF_VIRTUALDESK,
    MOUSEEVENTF_WHEEL,
    WHEEL_DELTA,
    Win32InputDriver,
)
from liveagent.reflex import ReflexMatcher


@pytest.mark.parametrize(
    ("instruction", "expected_type", "expected_keys", "expected_key", "expected_dy"),
    [
        ("Open a new tab", ActionType.HOTKEY, ["ctrl", "t"], None, 0),
        ("Please close this tab.", ActionType.HOTKEY, ["ctrl", "w"], None, 0),
        ("switch to the previous tab", ActionType.HOTKEY, ["ctrl", "shift", "tab"], None, 0),
        ("Refresh!", ActionType.HOTKEY, ["ctrl", "r"], None, 0),
        ("Copy", ActionType.HOTKEY, ["ctrl", "c"], None, 0),
        ("paste here", ActionType.HOTKEY, ["ctrl", "v"], None, 0),
        ("Scroll down", ActionType.SCROLL, [], None, -3),
        ("scroll up", ActionType.SCROLL, [], None, 3),
        ("Mute", ActionType.PRESS_KEY, [], "volume_mute", 0),
    ],
)
def test_reflex_matches_deterministic_commands(
    instruction: str,
    expected_type: ActionType,
    expected_keys: list[str],
    expected_key: str | None,
    expected_dy: int,
) -> None:
    matcher = ReflexMatcher()
    action = matcher.match(instruction)

    assert action is not None
    assert action.action_type == expected_type
    assert action.keys == expected_keys
    assert action.key == expected_key
    assert action.scroll_dy == expected_dy
    assert action.metadata.source_tier == SourceTier.REFLEX


@pytest.mark.parametrize(
    "complex_or_ambiguous",
    [
        "",
        "   ",
        "Click the settings icon at the top right",
        "Find the assignment in Downloads, copy it, and prepare an email",
        "Copy this paragraph and send it to Alex",
        "Delete my important files",
        "Open github.com in a new tab",
        "Paste my password into the form",
    ],
)
def test_reflex_ignores_visual_complex_or_ambiguous_instructions(complex_or_ambiguous: str) -> None:
    matcher = ReflexMatcher()
    assert matcher.match(complex_or_ambiguous) is None


def test_reflex_has_no_ai_or_network_dependencies_and_low_latency() -> None:
    matcher = ReflexMatcher()
    start = time.perf_counter()
    for _ in range(100):
        action = matcher.match("open a new tab")
        assert action is not None
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 200.0

    # Verify in a clean subprocess that liveagent.reflex imports neither httpx nor mss
    probe = (
        "import sys; "
        "from liveagent.reflex import ReflexMatcher; "
        "m = ReflexMatcher(); "
        "assert m.match('open a new tab') is not None; "
        "assert 'httpx' not in sys.modules; "
        "assert 'mss' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_win32_driver_builds_correct_multimonitor_and_keyboard_inputs() -> None:
    sent_batches: list[list[object]] = []

    def fake_send(items: list[object]) -> None:
        sent_batches.append(items)

    # Virtual desktop with monitor to the left: x=[-1920..1920), width=3840, height=1080
    driver = Win32InputDriver(
        send_fn=fake_send,  # type: ignore[arg-type]
        bounds_fn=lambda: (-1920, 0, 3840, 1080),
        key_delay_seconds=0.0,
    )

    driver.click(-1920, 0, double=False, modifiers=["ctrl"])
    assert len(sent_batches) == 3  # mod down, move+click, mod up
    move_inp = sent_batches[1][0]
    assert move_inp.mi.dx == 0
    assert move_inp.mi.dy == 0
    assert move_inp.mi.dwFlags == (MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)
    assert sent_batches[1][1].mi.dwFlags == MOUSEEVENTF_LEFTDOWN
    assert sent_batches[1][2].mi.dwFlags == MOUSEEVENTF_LEFTUP
    assert sent_batches[2][0].ki.dwFlags & KEYEVENTF_KEYUP

    sent_batches.clear()
    driver.scroll(0, -3)
    assert len(sent_batches) == 1
    assert sent_batches[0][0].mi.dwFlags == MOUSEEVENTF_WHEEL
    # Signed -3 * 120 = -360 represented as unsigned 32-bit DWORD
    assert sent_batches[0][0].mi.mouseData == ((-3 * WHEEL_DELTA) & 0xFFFFFFFF)

    sent_batches.clear()
    driver.press_key("volume_mute")
    assert sent_batches[0][0].ki.wVk == 0xAD
    assert sent_batches[0][0].ki.dwFlags & KEYEVENTF_EXTENDEDKEY

    sent_batches.clear()
    driver.type_text("Hi")
    assert len(sent_batches[0]) == 4  # H down, H up, i down, i up
    assert sent_batches[0][0].ki.wScan == ord("H")
    assert sent_batches[0][0].ki.dwFlags == KEYEVENTF_UNICODE

    sent_batches.clear()
    driver.hotkey(["ctrl", "t"])
    assert len(sent_batches) == 2
    assert [ev.ki.wVk for ev in sent_batches[0]] == [0x11, 0x54]
    assert [ev.ki.wVk for ev in sent_batches[1]] == [0x54, 0x11]
    assert all(ev.ki.dwFlags & KEYEVENTF_KEYUP for ev in sent_batches[1])

    # CRLF should emit a single Enter key rather than Unicode CR + Enter
    sent_batches.clear()
    driver.type_text("a\r\nb")
    assert len(sent_batches[0]) == 6  # a(2), enter(2), b(2)


def test_win32_hotkey_releases_keys_even_if_sleep_interrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent_batches: list[list[object]] = []
    driver = Win32InputDriver(
        send_fn=lambda items: sent_batches.append(items),  # type: ignore[arg-type]
        bounds_fn=lambda: (0, 0, 1920, 1080),
        key_delay_seconds=0.05,
    )

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt()

    monkeypatch.setattr(time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        driver.hotkey(["ctrl", "t"])

    assert len(sent_batches) == 2
    assert all(ev.ki.dwFlags & KEYEVENTF_KEYUP for ev in sent_batches[1])


