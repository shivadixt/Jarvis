"""Provider-independent Action schema shared across all agent tiers and backends."""

from __future__ import annotations

from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ActionType(str, Enum):
    """Supported desktop and browser interaction primitives."""

    CLICK = "CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    MOVE = "MOVE"
    SCROLL = "SCROLL"
    PRESS_KEY = "PRESS_KEY"
    HOTKEY = "HOTKEY"
    TYPE_TEXT = "TYPE_TEXT"
    WAIT = "WAIT"
    SCREENSHOT = "SCREENSHOT"


class CoordinateSpace(str, Enum):
    """Reference frame for normalized 0..1000 coordinates."""

    MONITOR = "monitor"
    WINDOW = "window"
    DESKTOP = "desktop"


class RiskCategory(str, Enum):
    """Coarse action risk classification."""

    SAFE = "safe"
    MODERATE = "moderate"
    DESTRUCTIVE = "destructive"


class SourceTier(str, Enum):
    """Intelligence tier that produced an action."""

    REFLEX = "reflex"
    LOCAL_VLM = "local_vlm"
    LOCAL_ROUTER = "local_router"
    CLOUD_VLM = "cloud_vlm"


class ScreenDimensions(BaseModel):
    """Physical screen or target region bounds, including multi-monitor offset and DPI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(ge=1)
    height: int = Field(ge=1)
    offset_x: int = 0
    offset_y: int = 0
    dpi_scale: float = Field(default=1.0, gt=0.0, le=8.0)


class ActionMetadata(BaseModel):
    """Audit and provenance metadata for an Action proposal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_tier: SourceTier
    provider: str = Field(min_length=1)
    model: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning: str | None = Field(default=None, max_length=500)
    raw_instruction: str | None = Field(default=None, max_length=500)


_POINTER_ACTIONS = frozenset({
    ActionType.CLICK,
    ActionType.DOUBLE_CLICK,
    ActionType.MOVE,
})


def _normalize_key_list(items: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in items:
        token = item.strip().lower()
        if not token:
            raise ValueError("Key names must not be empty")
        cleaned.append(token)
    return cleaned


class StructuredTarget(BaseModel):
    """Provider-independent structured locator for browser DOM/ARIA or Windows UIA controls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str | None = Field(default=None, max_length=100)
    name: str | None = Field(default=None, max_length=200)
    label: str | None = Field(default=None, max_length=200)
    text: str | None = Field(default=None, max_length=200)
    automation_id: str | None = Field(default=None, max_length=200)
    css_selector: str | None = Field(default=None, max_length=200)
    window_title: str | None = Field(default=None, max_length=200)
    app_name: str | None = Field(default=None, max_length=100)
    exact: bool = False
    index: int = Field(default=0, ge=0, le=100)

    @field_validator(
        "role",
        "name",
        "label",
        "text",
        "automation_id",
        "css_selector",
        "window_title",
        "app_name",
    )
    @classmethod
    def _strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _require_locator(self) -> StructuredTarget:
        if not any((
            self.role,
            self.name,
            self.label,
            self.text,
            self.automation_id,
            self.css_selector,
        )):
            raise ValueError(
                "StructuredTarget requires at least one of: "
                "role, name, label, text, automation_id, css_selector"
            )
        return self


class Action(BaseModel):
    """Strict, provider-independent Action contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = Field(default_factory=lambda: str(uuid4()))
    schema_version: str = "1.0"
    action_type: ActionType
    target_description: str = Field(min_length=1, max_length=300)
    target: StructuredTarget | None = None

    x: int | None = Field(default=None, ge=0, le=1000)
    y: int | None = Field(default=None, ge=0, le=1000)
    coordinate_space: CoordinateSpace = CoordinateSpace.MONITOR
    monitor_id: int | None = Field(default=1, ge=0)
    screen_dimensions: ScreenDimensions | None = None

    text: str | None = None
    key: str | None = None
    keys: list[str] = Field(default_factory=list)
    modifiers: list[str] = Field(default_factory=list)

    scroll_dx: int = Field(default=0, ge=-50, le=50)
    scroll_dy: int = Field(default=0, ge=-50, le=50)
    wait_seconds: float | None = Field(default=None, gt=0.0, le=30.0)

    timeout_seconds: float = Field(default=5.0, gt=0.0, le=60.0)
    risk_category: RiskCategory = RiskCategory.MODERATE
    requires_confirmation: bool = True
    metadata: ActionMetadata

    @field_validator("target_description")
    @classmethod
    def _clean_description(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("target_description must not be blank")
        return cleaned

    @field_validator("key")
    @classmethod
    def _normalize_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            raise ValueError("key must not be blank")
        return cleaned

    @field_validator("keys", "modifiers")
    @classmethod
    def _clean_keys(cls, values: list[str]) -> list[str]:
        return _normalize_key_list(values)

    @model_validator(mode="after")
    def _validate_action_requirements(self) -> Action:
        if self.action_type in _POINTER_ACTIONS:
            if (self.x is None) != (self.y is None):
                raise ValueError(f"{self.action_type.value} coordinates must specify both x and y or neither")
            if self.target is None and (self.x is None or self.y is None):
                raise ValueError(
                    f"{self.action_type.value} requires either (x, y) coordinates or a structured target"
                )
        elif self.action_type == ActionType.SCROLL:
            if self.scroll_dx == 0 and self.scroll_dy == 0:
                raise ValueError("SCROLL requires non-zero scroll_dx or scroll_dy")
            if (self.x is None) != (self.y is None):
                raise ValueError("SCROLL coordinates must specify both x and y or neither")
        elif self.action_type == ActionType.PRESS_KEY:
            if not self.key:
                raise ValueError("PRESS_KEY requires key")
        elif self.action_type == ActionType.HOTKEY:
            if len(self.keys) < 2:
                raise ValueError("HOTKEY requires at least two keys in keys")
        elif self.action_type == ActionType.TYPE_TEXT:
            if self.text is None or self.text == "":
                raise ValueError("TYPE_TEXT requires non-empty text")
        elif self.action_type == ActionType.WAIT:
            if self.wait_seconds is None:
                raise ValueError("WAIT requires wait_seconds")
        elif self.action_type == ActionType.SCREENSHOT:
            if self.monitor_id is None:
                raise ValueError("SCREENSHOT requires monitor_id")

        if (
            self.action_type not in _POINTER_ACTIONS
            and self.action_type != ActionType.SCROLL
            and (self.x is not None or self.y is not None)
        ):
            raise ValueError(f"{self.action_type.value} must not include x/y coordinates")

        return self
