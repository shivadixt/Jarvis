"""Playwright-based structured browser backend (Layer 2 primary interaction tier)."""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import urlparse

from liveagent.actions.schema import Action, ActionType, ScreenDimensions, StructuredTarget
from liveagent.actions.validator import ActionValidationError, ActionValidator
from liveagent.browser.locator import (
    LocatorResolutionError,
    parse_aria_snapshot,
    resolve_locator,
)
from liveagent.interfaces.backend import (
    BackendKind,
    ControlSnapshot,
    ExecutionResult,
    ScreenFrame,
)
from liveagent.safety.kill_switch import EmergencyStopError, KillSwitch

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

_MODIFIER_MAP: dict[str, str] = {
    "ctrl": "Control",
    "alt": "Alt",
    "shift": "Shift",
    "win": "Meta",
}

_KEY_MAP: dict[str, str] = {
    **_MODIFIER_MAP,
    "enter": "Enter",
    "return": "Enter",
    "tab": "Tab",
    "escape": "Escape",
    "esc": "Escape",
    "space": "Space",
    "backspace": "Backspace",
    "delete": "Delete",
    "insert": "Insert",
    "home": "Home",
    "end": "End",
    "page_up": "PageUp",
    "page_down": "PageDown",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "caps_lock": "CapsLock",
    "pause": "Pause",
    "print_screen": "PrintScreen",
    "volume_mute": "AudioVolumeMute",
    "volume_up": "AudioVolumeUp",
    "volume_down": "AudioVolumeDown",
    **{f"f{n}": f"F{n}" for n in range(1, 13)},
}

_BROWSER_APP_HINTS = frozenset({"chrome", "msedge", "edge", "chromium", "firefox", "brave", "browser"})


def map_playwright_key(token: str) -> str:
    """Convert a canonical Action key token into a Playwright keyboard key name."""
    lowered = token.strip().lower()
    return _KEY_MAP.get(lowered, lowered)


class PlaywrightBrowserBackend:
    """Structured DOM/ARIA browser automation backend using Playwright (lazy-imported)."""

    def __init__(
        self,
        *,
        cdp_url: str | None = None,
        channel: str = "chrome",
        headless: bool = False,
        local_only: bool = True,
        validator: ActionValidator | None = None,
        kill_switch: KillSwitch | None = None,
        page: Any | None = None,
        context: Any | None = None,
    ) -> None:
        if cdp_url is not None and local_only:
            host = urlparse(cdp_url).hostname
            if host not in _LOCAL_HOSTS:
                raise ValueError("local_only=True requires browser_cdp_url to target localhost/loopback")
        self._cdp_url = cdp_url
        self._channel = channel
        self._headless = headless
        self._local_only = local_only
        self._validator = validator or ActionValidator()
        self._kill_switch = kill_switch

        self._playwright: Any | None = None
        self._browser: Any | None = None
        self._owns_browser = False
        self._context: Any | None = context
        self._page: Any | None = page

    @property
    def kind(self) -> BackendKind:
        return "browser"

    def is_available(self) -> bool:
        """Return True if already attached to a page/context or CDP endpoint is configured."""
        return self._page is not None or self._context is not None or self._cdp_url is not None

    def connect_cdp(self, cdp_url: str | None = None) -> None:
        """Attach to an existing Chromium/Chrome/Edge browser via Chrome DevTools Protocol."""
        target_url = cdp_url or self._cdp_url
        if not target_url:
            raise RuntimeError("No browser_cdp_url configured")
        if self._local_only:
            host = urlparse(target_url).hostname
            if host not in _LOCAL_HOSTS:
                raise ValueError("local_only=True requires CDP endpoint on localhost/loopback")

        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.connect_over_cdp(target_url, timeout=5000)
        self._owns_browser = False
        if self._browser.contexts:
            self._context = self._browser.contexts[0]
        else:
            self._context = self._browser.new_context()
        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()
        self._cdp_url = target_url
        logger.info("Connected Playwright backend to CDP endpoint %s", target_url)

    def launch(self, *, channel: str | None = None, headless: bool | None = None) -> None:
        """Launch an installed browser channel cleanly without persisting profile data."""
        from playwright.sync_api import sync_playwright

        chosen_channel = channel or self._channel
        chosen_headless = self._headless if headless is None else headless

        self._playwright = sync_playwright().start()
        launch_kwargs: dict[str, Any] = {"headless": chosen_headless}
        if chosen_channel != "chromium":
            launch_kwargs["channel"] = chosen_channel
        self._browser = self._playwright.chromium.launch(**launch_kwargs)
        self._owns_browser = True
        self._context = self._browser.new_context()
        self._page = self._context.new_page()
        logger.info("Launched Playwright browser (channel=%s, headless=%s)", chosen_channel, chosen_headless)

    def close(self) -> None:
        """Detach cleanly; only closes the browser process if this backend launched it."""
        if self._owns_browser and self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                logger.debug("Ignoring error closing Playwright browser")
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                logger.debug("Ignoring error stopping Playwright runtime")
        self._playwright = None
        self._browser = None
        self._context = None
        self._page = None
        self._owns_browser = False

    def __enter__(self) -> PlaywrightBrowserBackend:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        if self._context is not None:
            pages = getattr(self._context, "pages", [])
            if pages:
                self._page = pages[-1]
                return self._page
            self._page = self._context.new_page()
            return self._page
        if self._cdp_url is not None:
            self.connect_cdp(self._cdp_url)
            assert self._page is not None
            return self._page
        raise RuntimeError("PlaywrightBrowserBackend is not attached to any browser page")

    def can_handle(self, action: Action) -> bool:
        """Determine whether this backend should attempt the action first."""
        if not self.is_available():
            return False
        if action.action_type == ActionType.WAIT:
            return False
        if action.target is not None:
            app_hint = (action.target.app_name or "").lower()
            if app_hint and app_hint not in _BROWSER_APP_HINTS:
                return False
            return True
        # Without a structured target, handle browser shortcuts when attached or CDP is configured.
        return self.is_available() and action.action_type in {
            ActionType.HOTKEY,
            ActionType.PRESS_KEY,
            ActionType.SCROLL,
            ActionType.SCREENSHOT,
        }

    def navigate(self, url: str, *, timeout_seconds: float = 15.0) -> str:
        """Navigate the active tab to an explicit http/https URL."""
        if self._kill_switch is not None:
            self._kill_switch.ensure_active()
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Only http/https URLs are permitted, got scheme '{parsed.scheme}'")
        page = self._ensure_page()
        page.goto(url.strip(), timeout=int(timeout_seconds * 1000), wait_until="domcontentloaded")
        return str(page.title())

    def discover_controls(
        self,
        *,
        window_title: str | None = None,
        max_elements: int = 100,
    ) -> ControlSnapshot:
        """Capture the page's ARIA accessibility snapshot and parsed interactive controls."""
        start = time.perf_counter()
        page = self._ensure_page()
        title = str(page.title())
        if window_title and window_title.lower() not in title.lower():
            return ControlSnapshot(
                backend="browser",
                context_title=title,
                elements=(),
                aria_snapshot="",
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        aria_text = str(page.aria_snapshot())
        elements, truncated = parse_aria_snapshot(
            aria_text,
            window_title=title,
            max_elements=max_elements,
        )
        return ControlSnapshot(
            backend="browser",
            context_title=title,
            elements=elements,
            aria_snapshot=aria_text[:8000],
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            truncated=truncated,
        )

    def capture_frame_in_memory(self) -> ScreenFrame:
        """Capture the current browser viewport strictly into memory (never saved to disk)."""
        start = time.perf_counter()
        page = self._ensure_page()
        png_bytes = bytes(page.screenshot(type="png"))
        viewport = page.viewport_size or {"width": 1280, "height": 720}
        w_px = int(viewport["width"])
        h_px = int(viewport["height"])
        return ScreenFrame(
            monitor_id=1,
            dimensions=ScreenDimensions(width=w_px, height=h_px, offset_x=0, offset_y=0, dpi_scale=1.0),
            png_bytes=png_bytes,
            image_width=w_px,
            image_height=h_px,
            capture_latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    def execute(self, action: Action) -> ExecutionResult:
        """Execute a validated Action via Playwright DOM/ARIA locators or page APIs."""
        start = time.perf_counter()
        dispatched = False

        try:
            if self._kill_switch is not None:
                self._kill_switch.ensure_active()
            self._validator.validate(action)

            page = self._ensure_page()
            timeout_ms = int(action.timeout_seconds * 1000)
            kind = action.action_type

            if kind in {ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.MOVE}:
                if action.target is None:
                    return self._unhandled(action, start, "No structured target provided for browser pointer action")
                locator = resolve_locator(page, action.target)
                pw_mods = [_MODIFIER_MAP[m] for m in action.modifiers if m in _MODIFIER_MAP]
                dispatched = True
                if kind == ActionType.MOVE:
                    locator.hover(timeout=timeout_ms)
                    msg = f"Hovered browser element: {action.target_description}"
                elif kind == ActionType.DOUBLE_CLICK:
                    locator.dblclick(modifiers=pw_mods or None, timeout=timeout_ms)
                    msg = f"Double-clicked browser element: {action.target_description}"
                else:
                    locator.click(modifiers=pw_mods or None, timeout=timeout_ms)
                    msg = f"Clicked browser element: {action.target_description}"

            elif kind == ActionType.TYPE_TEXT:
                assert action.text is not None
                if action.target is None:
                    return self._unhandled(action, start, "No structured target provided for browser TYPE_TEXT")
                locator = resolve_locator(page, action.target)
                dispatched = True
                locator.fill(action.text, timeout=timeout_ms)
                msg = f"Filled {len(action.text)} characters into browser element"

            elif kind == ActionType.SCROLL:
                if action.target is not None:
                    locator = resolve_locator(page, action.target)
                    dispatched = True
                    locator.scroll_into_view_if_needed(timeout=timeout_ms)
                else:
                    dispatched = True
                # Layer 1 convention: negative scroll_dy = down; Playwright wheel: positive delta_y = down.
                page.mouse.wheel(action.scroll_dx * 100, -action.scroll_dy * 100)
                msg = f"Scrolled browser page dx={action.scroll_dx}, dy={action.scroll_dy}"

            elif kind == ActionType.PRESS_KEY:
                assert action.key is not None
                combo = "+".join([*(_MODIFIER_MAP[m] for m in action.modifiers), map_playwright_key(action.key)])
                if action.target is not None:
                    locator = resolve_locator(page, action.target)
                    dispatched = True
                    locator.press(combo, timeout=timeout_ms)
                else:
                    dispatched = True
                    page.keyboard.press(combo)
                msg = f"Pressed browser key '{combo}'"

            elif kind == ActionType.HOTKEY:
                dispatched = True
                msg = self._execute_hotkey(page, action.keys)

            elif kind == ActionType.SCREENSHOT:
                dispatched = True
                frame = self.capture_frame_in_memory()
                msg = (
                    f"Captured browser viewport in memory "
                    f"({frame.image_width}x{frame.image_height}, {frame.byte_size} bytes)"
                )

            else:
                return self._unhandled(action, start, f"Action type {kind.value} not handled by browser backend")

            return ExecutionResult(
                success=True,
                action_id=action.action_id,
                action_type=action.action_type,
                executed=True,
                dry_run=False,
                message=msg,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                backend_used="browser",
            )
        except EmergencyStopError as exc:
            return self._failed(action, start, False, "Execution aborted by emergency kill switch", str(exc))
        except (LocatorResolutionError, ActionValidationError) as exc:
            return self._unhandled(action, start, str(exc))
        except Exception as exc:
            logger.warning("Playwright execution failed (dispatched=%s): %s", dispatched, exc)
            return self._failed(action, start, dispatched, f"Browser execution failed: {exc}", str(exc))

    def _execute_hotkey(self, page: Any, keys: list[str]) -> str:
        key_tuple = tuple(keys)
        context = self._context

        if key_tuple == ("ctrl", "t") and context is not None:
            self._page = context.new_page()
            return "Opened new browser tab via Playwright"
        if key_tuple == ("ctrl", "w"):
            page.close()
            if context is not None and getattr(context, "pages", None):
                self._page = context.pages[-1]
            else:
                self._page = None
            return "Closed browser tab via Playwright"
        if key_tuple == ("ctrl", "tab") and context is not None and getattr(context, "pages", None):
            pages = list(context.pages)
            idx = pages.index(page) if page in pages else -1
            self._page = pages[(idx + 1) % len(pages)]
            self._page.bring_to_front()
            return "Switched to next browser tab via Playwright"
        if (
            key_tuple == ("ctrl", "shift", "tab")
            and context is not None
            and getattr(context, "pages", None)
        ):
            pages = list(context.pages)
            idx = pages.index(page) if page in pages else 0
            self._page = pages[(idx - 1) % len(pages)]
            self._page.bring_to_front()
            return "Switched to previous browser tab via Playwright"
        if key_tuple == ("ctrl", "r"):
            page.reload(wait_until="domcontentloaded")
            return "Reloaded browser page via Playwright"
        if key_tuple == ("alt", "left"):
            page.go_back(wait_until="domcontentloaded")
            return "Navigated browser back via Playwright"
        if key_tuple == ("alt", "right"):
            page.go_forward(wait_until="domcontentloaded")
            return "Navigated browser forward via Playwright"

        combo = "+".join(map_playwright_key(k) for k in keys)
        page.keyboard.press(combo)
        return f"Pressed browser hotkey '{combo}'"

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
            backend_used="browser",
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
            backend_used="browser",
        )
