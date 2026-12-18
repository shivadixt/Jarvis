"""Shared Action schema, coordinate conversions, validation, and execution."""

from liveagent.actions.coordinates import (
    CoordinateError,
    logical_to_physical_pixels,
    normalize_provider_coordinate,
    normalized_to_screen_pixels,
    physical_to_logical_pixels,
    pixels_to_normalized,
)
from liveagent.actions.router import UnifiedBackendRouter
from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    CoordinateSpace,
    RiskCategory,
    ScreenDimensions,
    SourceTier,
    StructuredTarget,
)
from liveagent.actions.validator import ActionValidationError, ActionValidator

__all__ = [
    "Action",
    "ActionMetadata",
    "ActionType",
    "ActionValidationError",
    "ActionValidator",
    "CoordinateError",
    "CoordinateSpace",
    "RiskCategory",
    "ScreenDimensions",
    "SourceTier",
    "StructuredTarget",
    "UnifiedBackendRouter",
    "logical_to_physical_pixels",
    "normalize_provider_coordinate",
    "normalized_to_screen_pixels",
    "physical_to_logical_pixels",
    "pixels_to_normalized",
]
