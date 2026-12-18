"""Protocol interfaces and shared runtime data structures."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Literal, Protocol

from liveagent.actions.schema import Action, ActionType, ScreenDimensions

BackendKind = Literal["browser", "uia", "pixel"]


@dataclass(frozen=True, slots=True)
class ScreenFrame:
    """In-memory screenshot frame; custom repr prevents accidental pixel/bytes logging."""

    monitor_id: int
    dimensions: ScreenDimensions
    png_bytes: bytes = field(repr=False)
    image_width: int
    image_height: int
    capture_latency_ms: float = 0.0

    def to_base64(self) -> str:
        """Encode in-memory PNG bytes as base64 for local VLM transport."""
        return base64.b64encode(self.png_bytes).decode("ascii")

    @property
    def byte_size(self) -> int:
        return len(self.png_bytes)


@dataclass(frozen=True, slots=True)
class ControlElement:
    """Discovered accessible control from browser ARIA/DOM or Windows UI Automation."""

    backend: BackendKind
    role: str
    name: str
    automation_id: str = ""
    label: str = ""
    text: str = ""
    window_title: str = ""
    enabled: bool = True
    bounds: tuple[int, int, int, int] | None = None


@dataclass(frozen=True, slots=True)
class ControlSnapshot:
    """Bounded snapshot of interactive controls discovered in a browser page or OS window."""

    backend: BackendKind
    context_title: str
    elements: tuple[ControlElement, ...]
    aria_snapshot: str = ""
    latency_ms: float = 0.0
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Outcome of running (or previewing) a validated Action."""

    success: bool
    action_id: str
    action_type: ActionType
    executed: bool
    dry_run: bool
    message: str
    latency_ms: float = 0.0
    error: str | None = None
    backend_used: str = ""


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of post-action verification."""

    verified: bool
    reason: str
    latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ConfirmationDecision:
    """User approval decision from a confirmation prompt."""

    approved: bool
    reason: str = ""


class ScreenCapturer(Protocol):
    """Protocol for in-memory screen capture providers."""

    def capture(self, monitor_id: int = 1, max_dimension: int | None = None) -> ScreenFrame:
        """Capture the requested monitor (or 0 for full virtual desktop) into memory."""
        ...


class VisionActionModel(Protocol):
    """Protocol for local or future cloud multimodal action proposers."""

    def propose_action(self, instruction: str, frame: ScreenFrame) -> Action:
        """Propose a validated Action for an instruction given a screenshot frame."""
        ...


class InputDriver(Protocol):
    """Low-level OS desktop input interface."""

    def click(
        self,
        x_px: int,
        y_px: int,
        *,
        double: bool = False,
        modifiers: list[str] | None = None,
    ) -> None: ...

    def move(self, x_px: int, y_px: int) -> None: ...

    def scroll(
        self,
        dx: int,
        dy: int,
        *,
        x_px: int | None = None,
        y_px: int | None = None,
    ) -> None: ...

    def press_key(self, key: str, modifiers: list[str] | None = None) -> None: ...

    def hotkey(self, keys: list[str]) -> None: ...

    def type_text(self, text: str) -> None: ...


class ActionBackend(Protocol):
    """Protocol for desktop, accessibility, or browser action execution backends."""

    def execute(self, action: Action) -> ExecutionResult:
        """Execute a validated Action."""
        ...


class StructuredActionBackend(Protocol):
    """Protocol for structured browser/accessibility backends with control discovery."""

    @property
    def kind(self) -> BackendKind: ...

    def is_available(self) -> bool: ...

    def can_handle(self, action: Action) -> bool: ...

    def discover_controls(
        self,
        *,
        window_title: str | None = None,
        max_elements: int = 100,
    ) -> ControlSnapshot: ...

    def execute(self, action: Action) -> ExecutionResult: ...


class ConfirmationProvider(Protocol):
    """Protocol for obtaining explicit user approval before execution."""

    def confirm(self, action: Action, reason: str) -> ConfirmationDecision:
        """Ask whether an action should proceed."""
        ...
