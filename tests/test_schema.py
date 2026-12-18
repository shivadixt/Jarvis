"""Focused tests for shared Action schema, coordinates, validator, and DTOs."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from liveagent.actions import (
    Action,
    ActionMetadata,
    ActionType,
    ActionValidationError,
    ActionValidator,
    CoordinateError,
    CoordinateSpace,
    RiskCategory,
    ScreenDimensions,
    SourceTier,
    logical_to_physical_pixels,
    normalize_provider_coordinate,
    normalized_to_screen_pixels,
    physical_to_logical_pixels,
    pixels_to_normalized,
)
from liveagent.interfaces import ScreenFrame


def _meta(tier: SourceTier = SourceTier.LOCAL_VLM) -> ActionMetadata:
    return ActionMetadata(source_tier=tier, provider="test-provider", model="qwen3-vl:2b-instruct")


def test_pointer_action_validates_and_normalizes_keys() -> None:
    action = Action(
        action_type=ActionType.CLICK,
        target_description="Settings icon at top right",
        x=950,
        y=40,
        modifiers=[" CTRL ", "Shift"],
        metadata=_meta(),
    )

    assert action.x == 950
    assert action.y == 40
    assert action.modifiers == ["ctrl", "shift"]
    assert action.requires_confirmation is True


@pytest.mark.parametrize(
    ("x", "y"),
    [(-1, 500), (1001, 500), (500, -1), (500, 1001)],
)
def test_out_of_range_normalized_coordinates_are_rejected(x: int, y: int) -> None:
    with pytest.raises(ValidationError):
        Action(
            action_type=ActionType.CLICK,
            target_description="Bad point",
            x=x,
            y=y,
            metadata=_meta(),
        )


def test_action_type_specific_field_rules_are_enforced() -> None:
    with pytest.raises(ValidationError, match="requires either \\(x, y\\) coordinates or a structured target"):
        Action(action_type=ActionType.DOUBLE_CLICK, target_description="Missing coords", metadata=_meta())

    with pytest.raises(ValidationError, match="non-zero scroll"):
        Action(action_type=ActionType.SCROLL, target_description="Zero scroll", metadata=_meta())

    with pytest.raises(ValidationError, match="at least two keys"):
        Action(action_type=ActionType.HOTKEY, target_description="Single key", keys=["ctrl"], metadata=_meta())

    with pytest.raises(ValidationError, match="must not include x/y"):
        Action(
            action_type=ActionType.PRESS_KEY,
            target_description="Unexpected coords",
            key="enter",
            x=10,
            y=20,
            metadata=_meta(),
        )


def test_coordinate_conversions_handle_offsets_and_dpi_scaling() -> None:
    # Secondary monitor placed to the left of primary monitor, 1920x1200 at 125% scaling
    monitor_left = ScreenDimensions(width=1920, height=1200, offset_x=-1920, offset_y=0, dpi_scale=1.25)

    assert normalized_to_screen_pixels(0, 0, monitor_left) == (-1920, 0)
    assert normalized_to_screen_pixels(1000, 1000, monitor_left) == (-1, 1199)
    assert normalized_to_screen_pixels(500, 500, monitor_left) == (-960, 600)

    nx, ny = pixels_to_normalized(-960, 600, monitor_left)
    assert (nx, ny) == (500, 500)

    assert normalize_provider_coordinate(999, provider_max=999) == 1000
    assert normalize_provider_coordinate(0, provider_max=999) == 0

    with pytest.raises(CoordinateError):
        normalize_provider_coordinate(1005, provider_max=1000)

    with pytest.raises(CoordinateError):
        pixels_to_normalized(100, 100, monitor_left)

    assert logical_to_physical_pixels(800, 600, 1.25) == (1000, 750)
    assert physical_to_logical_pixels(1000, 750, 1.25) == (800.0, 600.0)


def test_action_validator_rejects_invalid_keys_versions_and_long_text() -> None:
    validator = ActionValidator(max_text_length=20)

    bad_version = Action(
        schema_version="2.0",
        action_type=ActionType.WAIT,
        target_description="Wait",
        wait_seconds=1.0,
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="schema_version"):
        validator.validate(bad_version)

    bad_key = Action(
        action_type=ActionType.PRESS_KEY,
        target_description="Unknown key",
        key="launch_nuclear_missile",
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="Unsupported key"):
        validator.validate(bad_key)

    dup_hotkey = Action(
        action_type=ActionType.HOTKEY,
        target_description="Duplicate key",
        keys=["ctrl", "ctrl"],
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="duplicates"):
        validator.validate(dup_hotkey)

    long_type = Action(
        action_type=ActionType.TYPE_TEXT,
        target_description="Too long",
        text="x" * 21,
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="exceeds Layer 1 limit"):
        validator.validate(long_type)

    window_action = Action(
        action_type=ActionType.CLICK,
        target_description="Window button",
        x=100,
        y=100,
        coordinate_space=CoordinateSpace.WINDOW,
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="screen_dimensions"):
        validator.validate(window_action)

    bad_mods_scroll = Action(
        action_type=ActionType.SCROLL,
        target_description="Scroll with invalid modifier",
        scroll_dy=-3,
        modifiers=["ctrl"],
        metadata=_meta(),
    )
    with pytest.raises(ActionValidationError, match="modifiers are not supported"):
        validator.validate(bad_mods_scroll)


def test_screen_frame_repr_does_not_leak_image_bytes() -> None:
    secret_bytes = b"\x89PNG-SECRET-PIXEL-PAYLOAD"
    frame = ScreenFrame(
        monitor_id=1,
        dimensions=ScreenDimensions(width=1920, height=1080),
        png_bytes=secret_bytes,
        image_width=1280,
        image_height=720,
        capture_latency_ms=4.2,
    )

    rendered = repr(frame)
    assert "SECRET-PIXEL-PAYLOAD" not in rendered
    assert "1280" in rendered
    assert frame.byte_size == len(secret_bytes)
