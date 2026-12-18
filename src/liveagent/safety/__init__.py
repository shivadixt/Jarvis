"""Safety policy, dry-run/confirmation gates, and emergency kill switch."""

from liveagent.safety.confirmation import (
    AutoDenyConfirmationProvider,
    CallbackConfirmationProvider,
    ConsoleConfirmationProvider,
)
from liveagent.safety.kill_switch import EmergencyStopError, KillSwitch, parse_hotkey_spec
from liveagent.safety.policy import PolicyDecision, SafetyPolicyEngine

__all__ = [
    "AutoDenyConfirmationProvider",
    "CallbackConfirmationProvider",
    "ConsoleConfirmationProvider",
    "EmergencyStopError",
    "KillSwitch",
    "PolicyDecision",
    "SafetyPolicyEngine",
    "parse_hotkey_spec",
]
