"""Windows UI Automation / pywinauto backend (Layer 2)."""

from liveagent.accessibility.uia_backend import (
    WindowsUIABackend,
    escape_pywinauto_text,
    to_pywinauto_key_sequence,
)

__all__ = [
    "WindowsUIABackend",
    "escape_pywinauto_text",
    "to_pywinauto_key_sequence",
]
