"""Deterministic Zero-AI command matcher producing shared Action contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass

from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    RiskCategory,
    SourceTier,
)

_POLITE_PREFIX_RE = re.compile(r"^(?:please|can you|could you|would you|just)\s+", re.IGNORECASE)
_POLITE_SUFFIX_RE = re.compile(r"\s+(?:please|now)$", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class ReflexRule:
    """Deterministic mapping from explicit normalized phrases to a safe Action."""

    name: str
    phrases: tuple[str, ...]
    action_type: ActionType
    target_description: str
    keys: tuple[str, ...] = ()
    key: str | None = None
    scroll_dx: int = 0
    scroll_dy: int = 0
    risk_category: RiskCategory = RiskCategory.SAFE


DEFAULT_REFLEX_RULES: tuple[ReflexRule, ...] = (
    ReflexRule(
        name="new_tab",
        phrases=("open a new tab", "open new tab", "new tab", "create a new tab", "create new tab"),
        action_type=ActionType.HOTKEY,
        target_description="Open a new browser tab (Ctrl+T)",
        keys=("ctrl", "t"),
    ),
    ReflexRule(
        name="close_tab",
        phrases=("close this tab", "close tab", "close current tab", "close the tab"),
        action_type=ActionType.HOTKEY,
        target_description="Close the current tab (Ctrl+W)",
        keys=("ctrl", "w"),
        risk_category=RiskCategory.MODERATE,
    ),
    ReflexRule(
        name="next_tab",
        phrases=("switch tab", "next tab", "switch to next tab", "switch to the next tab", "go to next tab"),
        action_type=ActionType.HOTKEY,
        target_description="Switch to next tab (Ctrl+Tab)",
        keys=("ctrl", "tab"),
    ),
    ReflexRule(
        name="previous_tab",
        phrases=(
            "previous tab",
            "prev tab",
            "switch to previous tab",
            "switch to the previous tab",
            "go to previous tab",
        ),
        action_type=ActionType.HOTKEY,
        target_description="Switch to previous tab (Ctrl+Shift+Tab)",
        keys=("ctrl", "shift", "tab"),
    ),
    ReflexRule(
        name="reopen_tab",
        phrases=("reopen closed tab", "reopen tab", "undo close tab"),
        action_type=ActionType.HOTKEY,
        target_description="Reopen last closed tab (Ctrl+Shift+T)",
        keys=("ctrl", "shift", "t"),
    ),
    ReflexRule(
        name="refresh",
        phrases=(
            "refresh",
            "refresh page",
            "refresh this page",
            "refresh the page",
            "reload",
            "reload page",
            "reload this page",
        ),
        action_type=ActionType.HOTKEY,
        target_description="Refresh current page (Ctrl+R)",
        keys=("ctrl", "r"),
    ),
    ReflexRule(
        name="copy",
        phrases=("copy", "copy this", "copy that", "copy selection"),
        action_type=ActionType.HOTKEY,
        target_description="Copy selection (Ctrl+C)",
        keys=("ctrl", "c"),
    ),
    ReflexRule(
        name="paste",
        phrases=("paste", "paste here", "paste it"),
        action_type=ActionType.HOTKEY,
        target_description="Paste from clipboard (Ctrl+V)",
        keys=("ctrl", "v"),
    ),
    ReflexRule(
        name="cut",
        phrases=("cut", "cut this", "cut selection"),
        action_type=ActionType.HOTKEY,
        target_description="Cut selection (Ctrl+X)",
        keys=("ctrl", "x"),
        risk_category=RiskCategory.MODERATE,
    ),
    ReflexRule(
        name="select_all",
        phrases=("select all", "highlight all"),
        action_type=ActionType.HOTKEY,
        target_description="Select all content (Ctrl+A)",
        keys=("ctrl", "a"),
    ),
    ReflexRule(
        name="undo",
        phrases=("undo", "undo that"),
        action_type=ActionType.HOTKEY,
        target_description="Undo last action (Ctrl+Z)",
        keys=("ctrl", "z"),
    ),
    ReflexRule(
        name="redo",
        phrases=("redo", "redo that"),
        action_type=ActionType.HOTKEY,
        target_description="Redo last action (Ctrl+Y)",
        keys=("ctrl", "y"),
    ),
    ReflexRule(
        name="scroll_down",
        phrases=("scroll down", "scroll down a bit", "scroll down slightly"),
        action_type=ActionType.SCROLL,
        target_description="Scroll down",
        scroll_dy=-3,
    ),
    ReflexRule(
        name="scroll_down_more",
        phrases=("scroll down more", "scroll down a lot", "scroll further down"),
        action_type=ActionType.SCROLL,
        target_description="Scroll down further",
        scroll_dy=-8,
    ),
    ReflexRule(
        name="scroll_up",
        phrases=("scroll up", "scroll up a bit", "scroll up slightly"),
        action_type=ActionType.SCROLL,
        target_description="Scroll up",
        scroll_dy=3,
    ),
    ReflexRule(
        name="scroll_up_more",
        phrases=("scroll up more", "scroll up a lot", "scroll further up"),
        action_type=ActionType.SCROLL,
        target_description="Scroll up further",
        scroll_dy=8,
    ),
    ReflexRule(
        name="mute_toggle",
        phrases=("mute", "unmute", "toggle mute", "mute audio", "mute sound", "mute volume"),
        action_type=ActionType.PRESS_KEY,
        target_description="Toggle system mute (Volume Mute)",
        key="volume_mute",
    ),
    ReflexRule(
        name="volume_up",
        phrases=("volume up", "increase volume", "turn volume up"),
        action_type=ActionType.PRESS_KEY,
        target_description="Increase system volume",
        key="volume_up",
    ),
    ReflexRule(
        name="volume_down",
        phrases=("volume down", "decrease volume", "turn volume down"),
        action_type=ActionType.PRESS_KEY,
        target_description="Decrease system volume",
        key="volume_down",
    ),
    ReflexRule(
        name="browser_back",
        phrases=("go back", "navigate back", "previous page"),
        action_type=ActionType.HOTKEY,
        target_description="Navigate back (Alt+Left)",
        keys=("alt", "left"),
    ),
    ReflexRule(
        name="browser_forward",
        phrases=("go forward", "navigate forward", "next page"),
        action_type=ActionType.HOTKEY,
        target_description="Navigate forward (Alt+Right)",
        keys=("alt", "right"),
    ),
    ReflexRule(
        name="find_on_page",
        phrases=("find on page", "search page", "open find"),
        action_type=ActionType.HOTKEY,
        target_description="Open Find dialog (Ctrl+F)",
        keys=("ctrl", "f"),
    ),
)


def normalize_instruction(text: str) -> str:
    """Normalize whitespace, punctuation, and polite wrappers without altering intent."""
    cleaned = text.strip().lower().rstrip(".!?")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    for _ in range(2):
        cleaned = _POLITE_PREFIX_RE.sub("", cleaned)
        cleaned = _POLITE_SUFFIX_RE.sub("", cleaned)
        cleaned = cleaned.strip()
    return cleaned


class ReflexMatcher:
    """Pure Python, offline rule table for instant deterministic command matching."""

    def __init__(self, rules: tuple[ReflexRule, ...] = DEFAULT_REFLEX_RULES) -> None:
        self._phrase_index: dict[str, ReflexRule] = {}
        for rule in rules:
            for phrase in rule.phrases:
                normalized = normalize_instruction(phrase)
                if normalized in self._phrase_index:
                    raise ValueError(f"Duplicate reflex phrase '{normalized}'")
                self._phrase_index[normalized] = rule

    def match(self, instruction: str) -> Action | None:
        """Return a validated Action if instruction matches an explicit reflex rule."""
        normalized = normalize_instruction(instruction)
        if not normalized:
            return None

        rule = self._phrase_index.get(normalized)
        if rule is None:
            return None

        return Action(
            action_type=rule.action_type,
            target_description=rule.target_description,
            key=rule.key,
            keys=list(rule.keys),
            scroll_dx=rule.scroll_dx,
            scroll_dy=rule.scroll_dy,
            risk_category=rule.risk_category,
            requires_confirmation=False,
            metadata=ActionMetadata(
                source_tier=SourceTier.REFLEX,
                provider="python-reflex",
                model=None,
                confidence=1.0,
                reasoning=f"Matched deterministic rule '{rule.name}'",
                raw_instruction=instruction.strip()[:500],
            ),
        )
