"""Optional Gemini cloud escalation layer (Layer 3)."""

from liveagent.cloud.escalation import EscalationDecision, EscalationPolicy, EscalationReason, TaskMode
from liveagent.cloud.gemini_adapter import (
    CloudPrivacyError,
    CloudStatus,
    DailyQuotaTracker,
    GeminiAuthError,
    GeminiCloudAdapter,
    GeminiError,
    GeminiOutputError,
    GeminiQuotaExceededError,
    GeminiRateLimitError,
    GeminiUnavailableError,
    is_api_key_configured,
    map_computer_use_action,
    shrink_image_for_cloud,
)

__all__ = [
    "CloudPrivacyError",
    "CloudStatus",
    "DailyQuotaTracker",
    "EscalationDecision",
    "EscalationPolicy",
    "EscalationReason",
    "GeminiAuthError",
    "GeminiCloudAdapter",
    "GeminiError",
    "GeminiOutputError",
    "GeminiQuotaExceededError",
    "GeminiRateLimitError",
    "GeminiUnavailableError",
    "TaskMode",
    "is_api_key_configured",
    "map_computer_use_action",
    "shrink_image_for_cloud",
]
