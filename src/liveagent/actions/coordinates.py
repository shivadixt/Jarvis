"""Normalized coordinate validation and multi-monitor/DPI pixel conversion."""

from __future__ import annotations

import math

from liveagent.actions.schema import ScreenDimensions

NORMALIZED_MIN = 0
NORMALIZED_MAX = 1000


class CoordinateError(ValueError):
    """Raised when normalized or screen coordinates are invalid or out of range."""


def normalize_provider_coordinate(value: float, provider_max: float = 1000.0) -> int:
    """Convert a provider-native coordinate (e.g. 0..999 or 0..1000) into 0..1000."""
    if not math.isfinite(value) or not math.isfinite(provider_max) or provider_max <= 0:
        raise CoordinateError("Coordinate and provider_max must be finite positive numbers")
    if value < 0.0 or value > provider_max:
        raise CoordinateError(
            f"Provider coordinate {value} is outside allowed range [0, {provider_max}]"
        )
    scaled = round((value / provider_max) * NORMALIZED_MAX)
    return max(NORMALIZED_MIN, min(NORMALIZED_MAX, scaled))


def normalized_to_screen_pixels(
    x: int,
    y: int,
    dimensions: ScreenDimensions,
) -> tuple[int, int]:
    """Convert normalized 0..1000 coordinates to physical virtual-desktop pixel coordinates."""
    if not (NORMALIZED_MIN <= x <= NORMALIZED_MAX and NORMALIZED_MIN <= y <= NORMALIZED_MAX):
        raise CoordinateError(f"Normalized coordinates ({x}, {y}) must be within 0..1000")

    span_x = max(0, dimensions.width - 1)
    span_y = max(0, dimensions.height - 1)
    px = dimensions.offset_x + round((x / NORMALIZED_MAX) * span_x)
    py = dimensions.offset_y + round((y / NORMALIZED_MAX) * span_y)

    max_px = dimensions.offset_x + span_x
    max_py = dimensions.offset_y + span_y
    px = max(dimensions.offset_x, min(max_px, px))
    py = max(dimensions.offset_y, min(max_py, py))
    return px, py


def pixels_to_normalized(
    px: int,
    py: int,
    dimensions: ScreenDimensions,
) -> tuple[int, int]:
    """Convert physical pixel coordinates within a region back to normalized 0..1000."""
    max_px = dimensions.offset_x + dimensions.width - 1
    max_py = dimensions.offset_y + dimensions.height - 1
    if not (dimensions.offset_x <= px <= max_px and dimensions.offset_y <= py <= max_py):
        raise CoordinateError(
            f"Pixel ({px}, {py}) lies outside region "
            f"[{dimensions.offset_x}..{max_px}, {dimensions.offset_y}..{max_py}]"
        )

    rel_x = px - dimensions.offset_x
    rel_y = py - dimensions.offset_y
    nx = 0 if dimensions.width == 1 else round((rel_x / (dimensions.width - 1)) * NORMALIZED_MAX)
    ny = 0 if dimensions.height == 1 else round((rel_y / (dimensions.height - 1)) * NORMALIZED_MAX)
    return nx, ny


def logical_to_physical_pixels(x: float, y: float, dpi_scale: float) -> tuple[int, int]:
    """Convert logical DIP coordinates into physical pixels using monitor DPI scale."""
    if not math.isfinite(dpi_scale) or dpi_scale <= 0:
        raise CoordinateError("dpi_scale must be positive and finite")
    return round(x * dpi_scale), round(y * dpi_scale)


def physical_to_logical_pixels(px: int, py: int, dpi_scale: float) -> tuple[float, float]:
    """Convert physical pixel coordinates into logical DIP coordinates."""
    if not math.isfinite(dpi_scale) or dpi_scale <= 0:
        raise CoordinateError("dpi_scale must be positive and finite")
    return px / dpi_scale, py / dpi_scale
