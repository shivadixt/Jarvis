"""Independent validation gate for Action proposals before safety and execution."""

from __future__ import annotations

from liveagent.actions.coordinates import CoordinateError, normalized_to_screen_pixels
from liveagent.actions.schema import Action, ActionType, CoordinateSpace, ScreenDimensions

SUPPORTED_SCHEMA_VERSION = "1.0"

ALLOWED_MODIFIERS: frozenset[str] = frozenset({"ctrl", "alt", "shift", "win"})

ALLOWED_KEYS: frozenset[str] = ALLOWED_MODIFIERS | frozenset({
    *(chr(code) for code in range(ord("a"), ord("z") + 1)),
    *(str(digit) for digit in range(10)),
    *(f"f{num}" for num in range(1, 13)),
    "enter",
    "return",
    "tab",
    "escape",
    "esc",
    "space",
    "backspace",
    "delete",
    "insert",
    "home",
    "end",
    "page_up",
    "page_down",
    "up",
    "down",
    "left",
    "right",
    "volume_mute",
    "volume_up",
    "volume_down",
    "print_screen",
    "pause",
    "caps_lock",
})


class ActionValidationError(ValueError):
    """Raised when an Action fails independent structural or bounds validation."""


class ActionValidator:
    """Validates Action contracts independently of whichever model/tier generated them."""

    def __init__(
        self,
        *,
        max_text_length: int = 200,
        max_timeout_seconds: float = 30.0,
    ) -> None:
        if max_text_length < 1:
            raise ValueError("max_text_length must be >= 1")
        self._max_text_length = max_text_length
        self._max_timeout_seconds = max_timeout_seconds

    def validate(
        self,
        action: Action,
        *,
        target_dimensions: ScreenDimensions | None = None,
    ) -> Action:
        """Validate schema version, key names, text bounds, and target coordinate space."""
        if action.schema_version != SUPPORTED_SCHEMA_VERSION:
            raise ActionValidationError(
                f"Unsupported schema_version '{action.schema_version}'; "
                f"expected '{SUPPORTED_SCHEMA_VERSION}'"
            )

        if action.timeout_seconds > self._max_timeout_seconds:
            raise ActionValidationError(
                f"timeout_seconds={action.timeout_seconds} exceeds limit "
                f"{self._max_timeout_seconds}"
            )

        for modifier in action.modifiers:
            if modifier not in ALLOWED_MODIFIERS:
                raise ActionValidationError(f"Unsupported modifier '{modifier}'")

        if action.modifiers and action.action_type not in {
            ActionType.CLICK,
            ActionType.DOUBLE_CLICK,
            ActionType.MOVE,
            ActionType.PRESS_KEY,
        }:
            raise ActionValidationError(
                f"modifiers are not supported for action_type '{action.action_type.value}'"
            )

        if action.key is not None and action.key not in ALLOWED_KEYS:
            raise ActionValidationError(f"Unsupported key '{action.key}'")

        if action.keys:
            if len(action.keys) > 4:
                raise ActionValidationError("HOTKEY supports at most 4 simultaneous keys")
            for key_name in action.keys:
                if key_name not in ALLOWED_KEYS:
                    raise ActionValidationError(f"Unsupported hotkey token '{key_name}'")
            if len(set(action.keys)) != len(action.keys):
                raise ActionValidationError("HOTKEY keys must not contain duplicates")

        if action.action_type == ActionType.TYPE_TEXT:
            assert action.text is not None
            if len(action.text) > self._max_text_length:
                raise ActionValidationError(
                    f"TYPE_TEXT length {len(action.text)} exceeds Layer 1 limit "
                    f"of {self._max_text_length} characters"
                )
            if "\x00" in action.text:
                raise ActionValidationError("TYPE_TEXT must not contain NUL bytes")

        if action.target is not None:
            if action.action_type in {ActionType.WAIT, ActionType.SCREENSHOT}:
                raise ActionValidationError(
                    f"Structured target is not supported for action_type '{action.action_type.value}'"
                )
            for field_name in (
                "role",
                "name",
                "label",
                "text",
                "automation_id",
                "css_selector",
                "window_title",
                "app_name",
            ):
                val = getattr(action.target, field_name)
                if val is not None and "\x00" in val:
                    raise ActionValidationError(
                        f"StructuredTarget.{field_name} must not contain NUL bytes"
                    )
            selector = action.target.css_selector
            if selector is not None:
                lowered = selector.lower()
                if "javascript:" in lowered or "\n" in selector or "\r" in selector:
                    raise ActionValidationError("StructuredTarget.css_selector contains unsafe characters")

        effective_dims = action.screen_dimensions or target_dimensions
        if action.coordinate_space == CoordinateSpace.WINDOW and effective_dims is None:
            raise ActionValidationError(
                "Window-relative coordinates require explicit screen_dimensions"
            )

        if action.x is not None and action.y is not None and effective_dims is not None:
            try:
                normalized_to_screen_pixels(action.x, action.y, effective_dims)
            except CoordinateError as exc:
                raise ActionValidationError(str(exc)) from exc

        return action
