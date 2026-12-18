"""Focused tests for PlaywrightBrowserBackend, ARIA parsing, and live headless Chrome."""

from __future__ import annotations

from typing import Any

import pytest

from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    SourceTier,
    StructuredTarget,
)
from liveagent.browser import (
    LocatorResolutionError,
    PlaywrightBrowserBackend,
    map_playwright_key,
    parse_aria_snapshot,
    resolve_locator,
)
from liveagent.safety.kill_switch import KillSwitch


def _meta() -> ActionMetadata:
    return ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="test")


class _FakeLocator:
    def __init__(self, name: str, count_val: int, log: list[tuple[str, Any]]) -> None:
        self.name = name
        self._count = count_val
        self._log = log

    def count(self) -> int:
        return self._count

    def nth(self, idx: int) -> _FakeLocator:
        self._log.append(("nth", (self.name, idx)))
        return self

    def click(self, **kwargs: Any) -> None:
        self._log.append(("click", (self.name, kwargs)))

    def dblclick(self, **kwargs: Any) -> None:
        self._log.append(("dblclick", (self.name, kwargs)))

    def hover(self, **kwargs: Any) -> None:
        self._log.append(("hover", (self.name, kwargs)))

    def fill(self, text: str, **kwargs: Any) -> None:
        self._log.append(("fill", (self.name, text)))

    def press(self, key: str, **kwargs: Any) -> None:
        self._log.append(("press", (self.name, key)))

    def scroll_into_view_if_needed(self, **kwargs: Any) -> None:
        self._log.append(("scroll_into_view", self.name))


class _FakePage:
    def __init__(self, title: str = "Test Page") -> None:
        self._title = title
        self.log: list[tuple[str, Any]] = []
        self.viewport_size = {"width": 1280, "height": 720}
        self.mouse = self
        self.keyboard = self
        self.available: dict[str, int] = {}

    def title(self) -> str:
        return self._title

    def get_by_role(self, role: str, name: str | None = None, exact: bool = False) -> _FakeLocator:
        key = f"role:{role}:{name}"
        return _FakeLocator(key, self.available.get(key, 0), self.log)

    def get_by_label(self, label: str, exact: bool = False) -> _FakeLocator:
        key = f"label:{label}"
        return _FakeLocator(key, self.available.get(key, 0), self.log)

    def get_by_test_id(self, test_id: str) -> _FakeLocator:
        key = f"testid:{test_id}"
        return _FakeLocator(key, self.available.get(key, 0), self.log)

    def get_by_placeholder(self, text: str, exact: bool = False) -> _FakeLocator:
        key = f"placeholder:{text}"
        return _FakeLocator(key, self.available.get(key, 0), self.log)

    def get_by_text(self, text: str, exact: bool = False) -> _FakeLocator:
        key = f"text:{text}"
        return _FakeLocator(key, self.available.get(key, 0), self.log)

    def locator(self, selector: str) -> _FakeLocator:
        key = f"css:{selector}"
        return _FakeLocator(key, self.available.get(key, 0), self.log)

    def wheel(self, dx: float, dy: float) -> None:
        self.log.append(("wheel", (dx, dy)))

    def press(self, combo: str) -> None:
        self.log.append(("kb_press", combo))

    def goto(self, url: str, **kwargs: Any) -> None:
        self.log.append(("goto", url))

    def reload(self, **kwargs: Any) -> None:
        self.log.append(("reload", True))

    def go_back(self, **kwargs: Any) -> None:
        self.log.append(("go_back", True))

    def go_forward(self, **kwargs: Any) -> None:
        self.log.append(("go_forward", True))

    def close(self) -> None:
        self.log.append(("close", True))

    def bring_to_front(self) -> None:
        self.log.append(("front", True))

    def aria_snapshot(self) -> str:
        return (
            '- navigation:\n'
            '  - link "Home"\n'
            '  - button "Submit"\n'
            '  - button "Disabled Btn" [disabled]\n'
            '  - textbox "Search": hello\n'
        )

    def screenshot(self, type: str = "png") -> bytes:
        return b"\x89PNG\r\n\x1a\nBROWSER"


class _FakeContext:
    def __init__(self, pages: list[_FakePage]) -> None:
        self.pages = pages

    def new_page(self) -> _FakePage:
        p = _FakePage("New Tab")
        self.pages.append(p)
        return p


def test_parse_aria_snapshot_extracts_interactive_controls_and_truncates() -> None:
    snap = _FakePage().aria_snapshot()
    els, truncated = parse_aria_snapshot(snap, window_title="Demo", max_elements=3)
    assert truncated is True
    assert [(e.role, e.name, e.enabled) for e in els] == [
        ("link", "Home", True),
        ("button", "Submit", True),
        ("button", "Disabled Btn", False),
    ]


def test_resolve_locator_prefers_role_and_label_over_css() -> None:
    page = _FakePage()
    page.available = {"role:button:Save": 1, "css:#save-btn": 1}
    target = StructuredTarget(role="button", name="Save", css_selector="#save-btn")
    loc = resolve_locator(page, target)
    assert loc.name == "role:button:Save"

    with pytest.raises(LocatorResolutionError):
        resolve_locator(page, StructuredTarget(role="button", name="Missing"))


def test_playwright_backend_executes_structured_actions_and_inverts_scroll() -> None:
    page1 = _FakePage("Tab 1")
    page1.available = {"role:button:Submit": 1, "label:Email": 1}
    ctx = _FakeContext([page1])
    ks = KillSwitch()
    backend = PlaywrightBrowserBackend(page=page1, context=ctx, kill_switch=ks)

    click_res = backend.execute(
        Action(
            action_type=ActionType.CLICK,
            target_description="Submit form button",
            target=StructuredTarget(role="button", name="Submit"),
            metadata=_meta(),
        )
    )
    assert click_res.success is True
    assert click_res.backend_used == "browser"
    assert ("click", ("role:button:Submit", {"modifiers": None, "timeout": 5000})) in page1.log

    fill_res = backend.execute(
        Action(
            action_type=ActionType.TYPE_TEXT,
            target_description="Enter email",
            target=StructuredTarget(label="Email"),
            text="alex@example.com",
            metadata=_meta(),
        )
    )
    assert fill_res.success is True
    assert ("fill", ("label:Email", "alex@example.com")) in page1.log

    # Layer 1 scroll_dy=-3 means scroll DOWN -> Playwright wheel delta_y must be POSITIVE (+300)
    scroll_res = backend.execute(
        Action(
            action_type=ActionType.SCROLL,
            target_description="Scroll down",
            scroll_dy=-3,
            metadata=_meta(),
        )
    )
    assert scroll_res.success is True
    assert ("wheel", (0, 300)) in page1.log

    tab_res = backend.execute(
        Action(
            action_type=ActionType.HOTKEY,
            target_description="New tab",
            keys=["ctrl", "t"],
            metadata=_meta(),
        )
    )
    assert tab_res.success is True
    assert len(ctx.pages) == 2

    # Missing element returns executed=False so router can safely fall back
    miss = backend.execute(
        Action(
            action_type=ActionType.CLICK,
            target_description="Nonexistent",
            target=StructuredTarget(role="button", name="Ghost"),
            metadata=_meta(),
        )
    )
    assert miss.success is False
    assert miss.executed is False

    # Unsafe navigation schemes and remote CDP under local_only must be rejected
    with pytest.raises(ValueError, match="http/https"):
        backend.navigate("javascript:alert(1)")
    with pytest.raises(ValueError, match="localhost/loopback"):
        PlaywrightBrowserBackend(cdp_url="http://remote-host:9222", local_only=True)

    # Kill switch halts execution
    ks.trigger("stop")
    stopped = backend.execute(
        Action(action_type=ActionType.SCROLL, target_description="Down", scroll_dy=-1, metadata=_meta())
    )
    assert stopped.success is False
    assert stopped.executed is False
    assert map_playwright_key("ctrl") == "Control"


def test_playwright_backend_can_handle_untargeted_hotkey_with_lazy_cdp_url() -> None:
    backend = PlaywrightBrowserBackend(cdp_url="http://127.0.0.1:9222")
    hotkey_action = Action(
        action_type=ActionType.HOTKEY,
        target_description="Open new tab",
        keys=["ctrl", "t"],
        metadata=_meta(),
    )
    assert backend.can_handle(hotkey_action) is True
    assert backend.can_handle(
        Action(action_type=ActionType.WAIT, target_description="Wait", wait_seconds=1.0, metadata=_meta())
    ) is False


def test_live_playwright_chrome_in_memory_dom_and_aria() -> None:
    """Smoke test real Playwright using already-installed Chrome and in-memory HTML."""
    pytest.importorskip("playwright")
    with PlaywrightBrowserBackend(channel="chrome", headless=True) as backend:
        backend.launch(channel="chrome", headless=True)
        page = backend._ensure_page()
        page.set_content(
            """
            <html><head><title>LiveAgent Test</title></head><body>
              <label for="q">Search Box</label>
              <input id="q" type="text" />
              <button onclick="document.getElementById('out').textContent = document.getElementById('q').value">
                Apply Filter
              </button>
              <div id="out"></div>
            </body></html>
            """
        )

        snap = backend.discover_controls(max_elements=20)
        assert snap.backend == "browser"
        assert snap.context_title == "LiveAgent Test"
        assert any(e.role == "button" and e.name == "Apply Filter" for e in snap.elements)

        r_fill = backend.execute(
            Action(
                action_type=ActionType.TYPE_TEXT,
                target_description="Search input",
                target=StructuredTarget(label="Search Box"),
                text="structured-ok",
                metadata=_meta(),
            )
        )
        assert r_fill.success is True

        r_click = backend.execute(
            Action(
                action_type=ActionType.CLICK,
                target_description="Apply Filter button",
                target=StructuredTarget(role="button", name="Apply Filter"),
                metadata=_meta(),
            )
        )
        assert r_click.success is True
        assert page.locator("#out").text_content() == "structured-ok"

        frame = backend.capture_frame_in_memory()
        assert frame.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
