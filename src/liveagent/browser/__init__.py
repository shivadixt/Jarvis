"""Playwright structured browser automation backend (Layer 2)."""

from liveagent.browser.locator import (
    LocatorResolutionError,
    parse_aria_snapshot,
    resolve_locator,
)
from liveagent.browser.playwright_backend import PlaywrightBrowserBackend, map_playwright_key

__all__ = [
    "LocatorResolutionError",
    "PlaywrightBrowserBackend",
    "map_playwright_key",
    "parse_aria_snapshot",
    "resolve_locator",
]
