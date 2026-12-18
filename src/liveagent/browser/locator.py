"""Safe Playwright locator resolution and ARIA snapshot parsing (no JS eval)."""

from __future__ import annotations

import re
from typing import Any

from liveagent.actions.schema import StructuredTarget
from liveagent.interfaces.backend import ControlElement

_ARIA_LINE_RE = re.compile(
    r'^\s*-\s+([a-zA-Z][\w-]*)(?:\s+"((?:\\.|[^"\\])*)")?(.*)$'
)

_INTERACTIVE_ROLES = frozenset({
    "button",
    "link",
    "textbox",
    "searchbox",
    "checkbox",
    "radio",
    "combobox",
    "listbox",
    "option",
    "menuitem",
    "tab",
    "switch",
    "slider",
    "spinbutton",
    "heading",
})


class LocatorResolutionError(LookupError):
    """Raised when a structured target cannot be located on the current browser page."""


def _escape_css_attr(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def resolve_locator(page: Any, target: StructuredTarget) -> Any:
    """Resolve a StructuredTarget using accessibility-first Playwright locators."""
    candidates: list[Any] = []

    if target.role and target.name:
        candidates.append(page.get_by_role(target.role, name=target.name, exact=target.exact))
    if target.label:
        candidates.append(page.get_by_label(target.label, exact=target.exact))
    if target.automation_id:
        candidates.append(page.get_by_test_id(target.automation_id))
        escaped_id = _escape_css_attr(target.automation_id)
        candidates.append(page.locator(f'[id="{escaped_id}"]'))
    if target.role and not target.name:
        candidates.append(page.get_by_role(target.role))
    if target.name and not target.role:
        candidates.append(page.get_by_label(target.name, exact=target.exact))
        candidates.append(page.get_by_placeholder(target.name, exact=target.exact))
        candidates.append(page.get_by_text(target.name, exact=target.exact))
    if target.text:
        candidates.append(page.get_by_text(target.text, exact=target.exact))
    if target.css_selector:
        candidates.append(page.locator(target.css_selector))

    for locator in candidates:
        try:
            count = int(locator.count())
        except Exception:
            continue
        if count > target.index:
            return locator.nth(target.index)

    raise LocatorResolutionError(
        f"Could not find browser element matching target (role={target.role!r}, "
        f"name={target.name!r}, label={target.label!r}, automation_id={target.automation_id!r}, "
        f"index={target.index})"
    )


def parse_aria_snapshot(
    snapshot_text: str,
    *,
    window_title: str = "",
    max_elements: int = 100,
    interactive_only: bool = True,
) -> tuple[tuple[ControlElement, ...], bool]:
    """Parse Playwright YAML aria_snapshot text into bounded ControlElement records."""
    elements: list[ControlElement] = []
    truncated = False

    for line in snapshot_text.splitlines():
        match = _ARIA_LINE_RE.match(line)
        if not match:
            continue
        role = match.group(1).lower()
        raw_name = match.group(2) or ""
        tail = match.group(3) or ""
        if interactive_only and role not in _INTERACTIVE_ROLES:
            continue
        name = raw_name.replace('\\"', '"').replace("\\\\", "\\").strip()
        enabled = "[disabled]" not in tail.lower()
        elements.append(
            ControlElement(
                backend="browser",
                role=role,
                name=name,
                window_title=window_title,
                enabled=enabled,
            )
        )
        if len(elements) >= max_elements:
            truncated = True
            break

    return tuple(elements), truncated
