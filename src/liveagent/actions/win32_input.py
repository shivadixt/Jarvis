"""Native Windows SendInput desktop driver using ctypes (multi-monitor & DPI-aware)."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import logging
import sys
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

# Windows SendInput constants
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

WHEEL_DELTA = 120

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

# Virtual-Key codes matching ALLOWED_KEYS in validator.py
_VK_CODES: dict[str, int] = {
    **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
    **{str(d): 0x30 + d for d in range(10)},
    **{f"f{n}": 0x70 + (n - 1) for n in range(1, 13)},
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "caps_lock": 0x14,
    "escape": 0x1B,
    "esc": 0x1B,
    "space": 0x20,
    "page_up": 0x21,
    "page_down": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "print_screen": 0x2C,
    "insert": 0x2D,
    "delete": 0x2E,
    "win": 0x5B,
    "volume_mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
}

_EXTENDED_KEYS: frozenset[str] = frozenset({
    "insert",
    "delete",
    "home",
    "end",
    "page_up",
    "page_down",
    "left",
    "up",
    "right",
    "down",
    "print_screen",
    "win",
    "volume_mute",
    "volume_down",
    "volume_up",
})


if sys.platform == "win32":
    ULONG_PTR = w.WPARAM

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", w.LONG),
            ("dy", w.LONG),
            ("mouseData", w.DWORD),
            ("dwFlags", w.DWORD),
            ("time", w.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", w.WORD),
            ("wScan", w.WORD),
            ("dwFlags", w.DWORD),
            ("time", w.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", w.DWORD),
            ("wParamL", w.WORD),
            ("wParamH", w.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [
            ("type", w.DWORD),
            ("u", _INPUT_UNION),
        ]

    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _USER32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _USER32.GetSystemMetrics.restype = ctypes.c_int
    _USER32.SendInput.argtypes = [w.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
    _USER32.SendInput.restype = w.UINT
    _USER32.SetProcessDpiAwarenessContext.argtypes = [w.HANDLE]
    _USER32.SetProcessDpiAwarenessContext.restype = w.BOOL
    _USER32.SetProcessDPIAware.argtypes = []
    _USER32.SetProcessDPIAware.restype = w.BOOL
else:  # pragma: no cover - non-Windows fallback types for static analysis
    INPUT = object  # type: ignore[misc, assignment]
    _USER32 = None


def ensure_dpi_aware() -> None:
    """Enable Per-Monitor V2 DPI awareness on Windows when available."""
    if sys.platform != "win32" or _USER32 is None:
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        _USER32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except (AttributeError, OSError):
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            _USER32.SetProcessDPIAware()
        except (AttributeError, OSError):
            logger.debug("Could not update Windows DPI awareness mode")


def _default_virtual_bounds() -> tuple[int, int, int, int]:
    assert _USER32 is not None
    v_left = int(_USER32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    v_top = int(_USER32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    v_width = int(_USER32.GetSystemMetrics(SM_CXVIRTUALSCREEN))
    v_height = int(_USER32.GetSystemMetrics(SM_CYVIRTUALSCREEN))
    return v_left, v_top, max(1, v_width), max(1, v_height)


def _default_send_inputs(items: list[INPUT]) -> None:
    if not items:
        return
    assert _USER32 is not None
    array_type = INPUT * len(items)
    buffer = array_type(*items)
    ctypes.set_last_error(0)
    sent = _USER32.SendInput(len(items), buffer, ctypes.sizeof(INPUT))
    if sent != len(items):
        raise ctypes.WinError(ctypes.get_last_error())


def _to_absolute_virtual(
    px: int,
    py: int,
    bounds: tuple[int, int, int, int],
) -> tuple[int, int]:
    v_left, v_top, v_width, v_height = bounds
    span_x = max(1, v_width - 1)
    span_y = max(1, v_height - 1)
    abs_x = round(((px - v_left) * 65535) / span_x)
    abs_y = round(((py - v_top) * 65535) / span_y)
    return max(0, min(65535, abs_x)), max(0, min(65535, abs_y))


def _key_event(key_name: str, *, key_up: bool) -> INPUT:
    vk = _VK_CODES.get(key_name.lower())
    if vk is None:
        raise ValueError(f"Unsupported Win32 virtual key: '{key_name}'")
    flags = KEYEVENTF_EXTENDEDKEY if key_name.lower() in _EXTENDED_KEYS else 0
    if key_up:
        flags |= KEYEVENTF_KEYUP
    return INPUT(
        type=INPUT_KEYBOARD,
        ki=KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0),
    )


def _mouse_move_event(abs_x: int, abs_y: int) -> INPUT:
    return INPUT(
        type=INPUT_MOUSE,
        mi=MOUSEINPUT(
            dx=abs_x,
            dy=abs_y,
            mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            time=0,
            dwExtraInfo=0,
        ),
    )


def _mouse_button_events(double: bool) -> list[INPUT]:
    click_pair = [
        INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, 0)),
        INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, 0)),
    ]
    if double:
        return click_pair + click_pair
    return click_pair


class Win32InputDriver:
    """Executes validated keyboard and mouse actions via Windows SendInput."""

    def __init__(
        self,
        *,
        send_fn: Callable[[list[INPUT]], None] | None = None,
        bounds_fn: Callable[[], tuple[int, int, int, int]] | None = None,
        key_delay_seconds: float = 0.01,
    ) -> None:
        if sys.platform != "win32" and send_fn is None:
            raise RuntimeError("Win32InputDriver requires Windows unless send_fn is injected")
        if send_fn is None:
            ensure_dpi_aware()
        self._send = send_fn or _default_send_inputs
        self._bounds = bounds_fn or _default_virtual_bounds
        self._key_delay = key_delay_seconds

    def move(self, x_px: int, y_px: int) -> None:
        abs_x, abs_y = _to_absolute_virtual(x_px, y_px, self._bounds())
        self._send([_mouse_move_event(abs_x, abs_y)])

    def click(
        self,
        x_px: int,
        y_px: int,
        *,
        double: bool = False,
        modifiers: list[str] | None = None,
    ) -> None:
        mods = modifiers or []
        abs_x, abs_y = _to_absolute_virtual(x_px, y_px, self._bounds())
        if mods:
            self._send([_key_event(mod, key_up=False) for mod in mods])
        try:
            self._send([_mouse_move_event(abs_x, abs_y), *_mouse_button_events(double)])
        finally:
            if mods:
                self._send([_key_event(mod, key_up=True) for mod in reversed(mods)])

    def scroll(
        self,
        dx: int,
        dy: int,
        *,
        x_px: int | None = None,
        y_px: int | None = None,
    ) -> None:
        events: list[INPUT] = []
        if x_px is not None and y_px is not None:
            abs_x, abs_y = _to_absolute_virtual(x_px, y_px, self._bounds())
            events.append(_mouse_move_event(abs_x, abs_y))
        if dy != 0:
            events.append(
                INPUT(
                    type=INPUT_MOUSE,
                    mi=MOUSEINPUT(
                        dx=0,
                        dy=0,
                        mouseData=ctypes.c_uint32(dy * WHEEL_DELTA).value,
                        dwFlags=MOUSEEVENTF_WHEEL,
                        time=0,
                        dwExtraInfo=0,
                    ),
                )
            )
        if dx != 0:
            events.append(
                INPUT(
                    type=INPUT_MOUSE,
                    mi=MOUSEINPUT(
                        dx=0,
                        dy=0,
                        mouseData=ctypes.c_uint32(dx * WHEEL_DELTA).value,
                        dwFlags=MOUSEEVENTF_HWHEEL,
                        time=0,
                        dwExtraInfo=0,
                    ),
                )
            )
        self._send(events)

    def press_key(self, key: str, modifiers: list[str] | None = None) -> None:
        mods = modifiers or []
        if mods:
            self._send([_key_event(mod, key_up=False) for mod in mods])
        try:
            self._send([_key_event(key, key_up=False), _key_event(key, key_up=True)])
        finally:
            if mods:
                self._send([_key_event(mod, key_up=True) for mod in reversed(mods)])

    def hotkey(self, keys: list[str]) -> None:
        if not keys:
            raise ValueError("hotkey requires at least one key")
        down_events = [_key_event(k, key_up=False) for k in keys]
        up_events = [_key_event(k, key_up=True) for k in reversed(keys)]
        self._send(down_events)
        try:
            if self._key_delay > 0:
                time.sleep(self._key_delay)
        finally:
            self._send(up_events)

    def type_text(self, text: str) -> None:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        events: list[INPUT] = []
        for ch in normalized:
            if ch == "\n":
                events.append(_key_event("enter", key_up=False))
                events.append(_key_event("enter", key_up=True))
                continue
            if ch == "\t":
                events.append(_key_event("tab", key_up=False))
                events.append(_key_event("tab", key_up=True))
                continue
            utf16 = ch.encode("utf-16-le")
            for offset in range(0, len(utf16), 2):
                code_unit = int.from_bytes(utf16[offset : offset + 2], "little")
                events.append(
                    INPUT(
                        type=INPUT_KEYBOARD,
                        ki=KEYBDINPUT(
                            wVk=0,
                            wScan=code_unit,
                            dwFlags=KEYEVENTF_UNICODE,
                            time=0,
                            dwExtraInfo=0,
                        ),
                    )
                )
                events.append(
                    INPUT(
                        type=INPUT_KEYBOARD,
                        ki=KEYBDINPUT(
                            wVk=0,
                            wScan=code_unit,
                            dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                            time=0,
                            dwExtraInfo=0,
                        ),
                    )
                )
        self._send(events)
