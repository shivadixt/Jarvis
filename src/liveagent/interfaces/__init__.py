"""Shared backend protocols and runtime data transfer objects."""

from liveagent.interfaces.backend import (
    ActionBackend,
    BackendKind,
    ConfirmationDecision,
    ConfirmationProvider,
    ControlElement,
    ControlSnapshot,
    ExecutionResult,
    InputDriver,
    ScreenCapturer,
    ScreenFrame,
    StructuredActionBackend,
    VerificationResult,
    VisionActionModel,
)

__all__ = [
    "ActionBackend",
    "BackendKind",
    "ConfirmationDecision",
    "ConfirmationProvider",
    "ControlElement",
    "ControlSnapshot",
    "ExecutionResult",
    "InputDriver",
    "ScreenCapturer",
    "ScreenFrame",
    "StructuredActionBackend",
    "VerificationResult",
    "VisionActionModel",
]
