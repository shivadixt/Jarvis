"""Emergency stop kill switch with Windows global hotkey listener."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import logging
import sys
import threading
from collections.abc import Callable

from liveagent.actions.win32_input import _VK_CODES

logger = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MOD_FLAGS: dict[str, int] = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
}


def _load_win32_apis() -> tuple[ctypes.WinDLL, ctypes.WinDLL]:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    kernel32.GetCurrentThreadId.argtypes = []
    kernel32.GetCurrentThreadId.restype = w.DWORD

    user32.RegisterHotKey.argtypes = [w.HWND, ctypes.c_int, w.UINT, w.UINT]
    user32.RegisterHotKey.restype = w.BOOL

    user32.UnregisterHotKey.argtypes = [w.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = w.BOOL

    user32.GetMessageW.argtypes = [ctypes.POINTER(w.MSG), w.HWND, w.UINT, w.UINT]
    user32.GetMessageW.restype = ctypes.c_int

    user32.TranslateMessage.argtypes = [ctypes.POINTER(w.MSG)]
    user32.TranslateMessage.restype = w.BOOL

    user32.DispatchMessageW.argtypes = [ctypes.POINTER(w.MSG)]
    user32.DispatchMessageW.restype = w.LPARAM

    user32.PostThreadMessageW.argtypes = [w.DWORD, w.UINT, w.WPARAM, w.LPARAM]
    user32.PostThreadMessageW.restype = w.BOOL

    return user32, kernel32


class EmergencyStopError(RuntimeError):
    """Raised when automation is halted by the emergency kill switch."""


def parse_hotkey_spec(spec: str) -> tuple[int, int]:
    """Parse a hotkey string (e.g. 'ctrl+alt+backspace') into Win32 (modifiers, vk)."""
    parts = [part.strip().lower() for part in spec.split("+") if part.strip()]
    if len(parts) < 2:
        raise ValueError(f"Emergency hotkey '{spec}' must include at least one modifier and one key")

    mod_mask = MOD_NOREPEAT
    main_key: str | None = None
    for token in parts:
        if token in _MOD_FLAGS:
            mod_mask |= _MOD_FLAGS[token]
        elif main_key is None:
            main_key = token
        else:
            raise ValueError(f"Emergency hotkey '{spec}' has multiple non-modifier keys")

    if mod_mask == MOD_NOREPEAT or main_key is None:
        raise ValueError(f"Emergency hotkey '{spec}' requires both modifier(s) and a primary key")

    vk = _VK_CODES.get(main_key)
    if vk is None:
        raise ValueError(f"Unsupported key '{main_key}' in emergency hotkey '{spec}'")
    return mod_mask, vk


class KillSwitch:
    """Thread-safe emergency stop mechanism backed by an optional Windows global hotkey."""

    def __init__(
        self,
        hotkey: str = "ctrl+alt+backspace",
        *,
        on_trigger: Callable[[str], None] | None = None,
    ) -> None:
        self._hotkey = hotkey
        self._mod_mask, self._vk = parse_hotkey_spec(hotkey)
        self._on_trigger = on_trigger

        self._lock = threading.Lock()
        self._stopped_event = threading.Event()
        self._reason: str = ""

        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready_event = threading.Event()
        self._start_error: Exception | None = None

    @property
    def hotkey(self) -> str:
        return self._hotkey

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def is_triggered(self) -> bool:
        return self._stopped_event.is_set()

    def ensure_active(self) -> None:
        """Raise EmergencyStopError if automation has been stopped."""
        if self._stopped_event.is_set():
            raise EmergencyStopError(
                f"Automation halted by emergency stop ({self.reason or 'triggered'}). "
                "Deliberate reset() is required before resuming."
            )

    def trigger(self, reason: str = "Emergency stop triggered") -> None:
        """Immediately halt pending and future actions until deliberate reset."""
        with self._lock:
            already = self._stopped_event.is_set()
            if not already:
                self._reason = reason
                self._stopped_event.set()
        if not already:
            logger.critical("AUTOMATION STOPPED: %s", reason)
            if self._on_trigger is not None:
                try:
                    self._on_trigger(reason)
                except Exception:
                    logger.exception("Error inside kill-switch callback")

    def reset(self, *, confirm: bool = False) -> None:
        """Deliberately clear the emergency stop state."""
        if not confirm:
            raise ValueError("Deliberate reactivation requires KillSwitch.reset(confirm=True)")
        with self._lock:
            self._stopped_event.clear()
            self._reason = ""
        logger.warning("Kill switch deliberately reset; automation re-enabled")

    def start_hotkey_listener(self) -> None:
        """Start the background Windows RegisterHotKey message loop on this thread."""
        if sys.platform != "win32":
            logger.debug("Global RegisterHotKey listener skipped on non-Windows platform")
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._ready_event.clear()
            self._start_error = None
            self._thread = threading.Thread(
                target=self._run_windows_loop,
                name="liveagent-killswitch",
                daemon=True,
            )
            self._thread.start()

        self._ready_event.wait(timeout=2.0)
        if self._start_error is not None:
            raise RuntimeError(
                f"Failed to register emergency hotkey '{self._hotkey}': {self._start_error}"
            ) from self._start_error

    def stop_hotkey_listener(self) -> None:
        """Post WM_QUIT and join the hotkey listener thread cleanly."""
        with self._lock:
            thread = self._thread
            thread_id = self._thread_id
        if thread is None:
            return
        if sys.platform == "win32" and thread_id is not None:
            user32, _ = _load_win32_apis()
            user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0)
        thread.join(timeout=2.0)
        with self._lock:
            self._thread = None
            self._thread_id = None

    def _run_windows_loop(self) -> None:  # pragma: no cover - OS message loop tested via stop/start
        user32, kernel32 = _load_win32_apis()
        hotkey_id = 0x4C41  # 'LA'
        self._thread_id = int(kernel32.GetCurrentThreadId())

        ctypes.set_last_error(0)
        registered = user32.RegisterHotKey(None, hotkey_id, self._mod_mask, self._vk)
        if not registered:
            self._start_error = ctypes.WinError(ctypes.get_last_error())
            self._ready_event.set()
            return

        logger.info("Emergency stop hotkey '%s' registered globally", self._hotkey)
        self._ready_event.set()

        msg = w.MSG()
        try:
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY and msg.wParam == hotkey_id:
                    self.trigger(f"Global emergency hotkey '{self._hotkey}' pressed")
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            user32.UnregisterHotKey(None, hotkey_id)
            logger.debug("Emergency stop hotkey '%s' unregistered", self._hotkey)

    def __enter__(self) -> KillSwitch:
        self.start_hotkey_listener()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop_hotkey_listener()
