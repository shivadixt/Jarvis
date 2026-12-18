"""Layer 1 offline DesktopAgent orchestrating Reflex -> Local VLM -> Safety -> Execution."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Literal

from liveagent.actions.schema import Action, SourceTier
from liveagent.actions.validator import ActionValidationError, ActionValidator
from liveagent.cloud.escalation import EscalationPolicy
from liveagent.cloud.gemini_adapter import GeminiCloudAdapter, GeminiError
from liveagent.config import AppSettings
from liveagent.core.telemetry import RuntimeMetrics, get_gpu_memory_mb, get_process_memory_mb
from liveagent.interfaces.backend import (
    ActionBackend,
    ConfirmationProvider,
    ExecutionResult,
    ScreenCapturer,
    ScreenFrame,
    VerificationResult,
    VisionActionModel,
)
from liveagent.reflex.matcher import ReflexMatcher
from liveagent.safety.confirmation import AutoDenyConfirmationProvider
from liveagent.safety.kill_switch import KillSwitch
from liveagent.safety.policy import PolicyDecision, SafetyPolicyEngine
from liveagent.vision.capture import CaptureError
from liveagent.vision.ollama_adapter import OllamaError

logger = logging.getLogger(__name__)

AgentStatus = Literal["executed", "dry_run", "denied", "blocked", "error", "answered"]


@dataclass(frozen=True, slots=True)
class AgentStepOutcome:
    """Complete auditable result of handling one user instruction."""

    status: AgentStatus
    message: str
    tier_used: SourceTier | None = None
    action: Action | None = None
    policy: PolicyDecision | None = None
    execution: ExecutionResult | None = None
    verification: VerificationResult | None = None
    metrics: RuntimeMetrics = RuntimeMetrics()


class DesktopAgent:
    """Coordinates Tier 1 Reflex, Tier 3 Local VLM, validation, safety, and execution."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        reflex: ReflexMatcher | None = None,
        capturer: ScreenCapturer | None = None,
        vision_model: VisionActionModel | None = None,
        validator: ActionValidator | None = None,
        policy: SafetyPolicyEngine | None = None,
        confirmation: ConfirmationProvider | None = None,
        executor: ActionBackend | None = None,
        kill_switch: KillSwitch | None = None,
        cloud_model: GeminiCloudAdapter | None = None,
        escalation_policy: EscalationPolicy | None = None,
        include_gpu_metrics: bool = False,
    ) -> None:
        self._settings = settings
        self._kill_switch = kill_switch or KillSwitch(hotkey=settings.emergency_stop_hotkey)
        self._reflex = reflex or ReflexMatcher()
        self._capturer = capturer
        self._vision_model = vision_model
        self._cloud_model = cloud_model
        self._escalation_policy = escalation_policy or (
            EscalationPolicy(settings, reflex=self._reflex) if cloud_model is not None else None
        )
        self._validator = validator or ActionValidator(
            max_timeout_seconds=max(settings.action_timeout_seconds, 30.0)
        )
        self._policy = policy or SafetyPolicyEngine(settings, kill_switch=self._kill_switch)
        self._confirmation = confirmation or AutoDenyConfirmationProvider()
        self._executor = executor
        self._include_gpu_metrics = include_gpu_metrics

    @property
    def kill_switch(self) -> KillSwitch:
        return self._kill_switch

    def reset_failures(self) -> None:
        """Reset consecutive execution failure count after operator review."""
        self._policy.reset_failures()

    def handle_instruction(self, instruction: str, *, monitor_id: int = 1) -> AgentStepOutcome:
        """Process a single user instruction strictly through the Layer 1 pipeline."""
        total_start = time.perf_counter()
        cleaned = instruction.strip()
        if not cleaned:
            return AgentStepOutcome(
                status="error",
                message="Instruction must not be empty",
                metrics=self._build_metrics(total_start=total_start),
            )

        if self._kill_switch.is_triggered():
            return AgentStepOutcome(
                status="blocked",
                message=(
                    f"Automation stopped by kill switch ({self._kill_switch.reason}). "
                    "Reset explicitly before continuing."
                ),
                metrics=self._build_metrics(total_start=total_start),
            )

        # Tier 1: Zero-AI Reflex Layer (no screenshots, no Ollama, no network)
        reflex_start = time.perf_counter()
        action = self._reflex.match(cleaned)
        reflex_ms = round((time.perf_counter() - reflex_start) * 1000.0, 3)

        capture_ms = 0.0
        inference_ms = 0.0
        frame: ScreenFrame | None = None

        if action is None:
            # Optional Layer 3 Gemini escalation (only when allowed by privacy & escalation policy).
            cloud_fallback_note: str | None = None
            if self._cloud_model is not None and self._escalation_policy is not None:
                esc = self._escalation_policy.evaluate(
                    cleaned,
                    consecutive_local_failures=self._policy.consecutive_failures,
                )
                if esc.should_escalate:
                    if esc.include_image and self._capturer is not None:
                        try:
                            frame = self._capturer.capture(
                                monitor_id=monitor_id,
                                max_dimension=self._settings.gemini_max_image_dimension,
                            )
                            capture_ms = frame.capture_latency_ms
                        except CaptureError as exc:
                            cloud_fallback_note = f"Screenshot unavailable for cloud: {exc}"
                            frame = None
                    if esc.task_mode == "answer":
                        infer_start = time.perf_counter()
                        try:
                            reply = self._cloud_model.answer_reasoning(
                                cleaned,
                                frame if esc.include_image else None,
                                use_heavy_model=esc.use_heavy_model,
                            )
                            inference_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)
                            return AgentStepOutcome(
                                status="answered",
                                message=reply,
                                tier_used=SourceTier.CLOUD_VLM,
                                metrics=self._build_metrics(
                                    total_start=total_start,
                                    reflex_ms=reflex_ms,
                                    capture_ms=capture_ms,
                                    inference_ms=inference_ms,
                                ),
                            )
                        except GeminiError as exc:
                            inference_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)
                            cloud_fallback_note = str(exc)
                            logger.warning("Gemini reasoning failed; falling back locally: %s", exc)
                    else:
                        infer_start = time.perf_counter()
                        try:
                            action = self._cloud_model.propose_action(
                                cleaned,
                                frame if esc.include_image else None,
                                use_heavy_model=esc.use_heavy_model,
                            )
                            inference_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)
                        except GeminiError as exc:
                            inference_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)
                            cloud_fallback_note = str(exc)
                            logger.warning("Gemini action failed; falling back locally: %s", exc)

            if action is None:
                # Visual understanding required locally -> capture in-memory screenshot & call local VLM
                if self._capturer is None or self._vision_model is None:
                    detail = (
                        f"Cloud fallback triggered ({cloud_fallback_note}), and "
                        if cloud_fallback_note
                        else ""
                    )
                    return AgentStepOutcome(
                        status="error",
                        message=(
                            f"{detail}command did not match a reflex rule and no local vision backend "
                            "is configured."
                        ),
                        metrics=self._build_metrics(
                            total_start=total_start,
                            reflex_ms=reflex_ms,
                            capture_ms=capture_ms,
                            inference_ms=inference_ms,
                        ),
                    )

                if frame is None:
                    try:
                        frame = self._capturer.capture(
                            monitor_id=monitor_id,
                            max_dimension=self._settings.max_screenshot_dimension,
                        )
                        capture_ms = frame.capture_latency_ms
                    except CaptureError as exc:
                        return AgentStepOutcome(
                            status="error",
                            message=f"Screenshot capture failed: {exc}",
                            metrics=self._build_metrics(total_start=total_start, reflex_ms=reflex_ms),
                        )

                infer_start = time.perf_counter()
                try:
                    action = self._vision_model.propose_action(cleaned, frame)
                    inference_ms += round((time.perf_counter() - infer_start) * 1000.0, 2)
                except OllamaError as exc:
                    inference_ms += round((time.perf_counter() - infer_start) * 1000.0, 2)
                    note = " (no cloud fallback)" if self._settings.local_only else ""
                    return AgentStepOutcome(
                        status="error",
                        message=f"Local vision model failed{note}: {exc}",
                        tier_used=SourceTier.LOCAL_VLM,
                        metrics=self._build_metrics(
                            total_start=total_start,
                            reflex_ms=reflex_ms,
                            capture_ms=capture_ms,
                            inference_ms=inference_ms,
                        ),
                    )

        tier_used = action.metadata.source_tier

        # Independent structural & coordinate validation gate
        try:
            target_dims = frame.dimensions if frame is not None else action.screen_dimensions
            action = self._validator.validate(action, target_dimensions=target_dims)
        except ActionValidationError as exc:
            return AgentStepOutcome(
                status="error",
                message=f"Proposed action failed validation: {exc}",
                tier_used=tier_used,
                action=action,
                metrics=self._build_metrics(
                    total_start=total_start,
                    reflex_ms=reflex_ms,
                    capture_ms=capture_ms,
                    inference_ms=inference_ms,
                ),
            )

        # Independent safety policy evaluation
        decision = self._policy.evaluate(action, user_instruction=cleaned)
        effective_action = action.model_copy(
            update={
                "risk_category": decision.effective_risk,
                "requires_confirmation": decision.requires_confirmation,
            }
        )

        if not decision.allowed:
            return AgentStepOutcome(
                status="blocked",
                message=decision.blocked_reason or "Blocked by safety policy",
                tier_used=tier_used,
                action=effective_action,
                policy=decision,
                metrics=self._build_metrics(
                    total_start=total_start,
                    reflex_ms=reflex_ms,
                    capture_ms=capture_ms,
                    inference_ms=inference_ms,
                ),
            )

        # Dry-run gate (default True)
        if decision.dry_run:
            return AgentStepOutcome(
                status="dry_run",
                message=(
                    f"[DRY RUN] Proposed {effective_action.action_type.value}: "
                    f"{effective_action.target_description}"
                ),
                tier_used=tier_used,
                action=effective_action,
                policy=decision,
                metrics=self._build_metrics(
                    total_start=total_start,
                    reflex_ms=reflex_ms,
                    capture_ms=capture_ms,
                    inference_ms=inference_ms,
                ),
            )

        # Explicit confirmation gate
        if decision.requires_confirmation:
            conf = self._confirmation.confirm(effective_action, "; ".join(decision.reasons))
            if not conf.approved:
                return AgentStepOutcome(
                    status="denied",
                    message=f"Execution cancelled: {conf.reason}",
                    tier_used=tier_used,
                    action=effective_action,
                    policy=decision,
                    metrics=self._build_metrics(
                        total_start=total_start,
                        reflex_ms=reflex_ms,
                        capture_ms=capture_ms,
                        inference_ms=inference_ms,
                    ),
                )

        if self._kill_switch.is_triggered():
            return AgentStepOutcome(
                status="blocked",
                message="Execution aborted: emergency kill switch activated before dispatch",
                tier_used=tier_used,
                action=effective_action,
                policy=decision,
                metrics=self._build_metrics(
                    total_start=total_start,
                    reflex_ms=reflex_ms,
                    capture_ms=capture_ms,
                    inference_ms=inference_ms,
                ),
            )

        if self._executor is None:
            return AgentStepOutcome(
                status="error",
                message="No ActionExecutor configured for live execution",
                tier_used=tier_used,
                action=effective_action,
                policy=decision,
                metrics=self._build_metrics(
                    total_start=total_start,
                    reflex_ms=reflex_ms,
                    capture_ms=capture_ms,
                    inference_ms=inference_ms,
                ),
            )

        exec_result = self._executor.execute(effective_action)
        if exec_result.success:
            self._policy.record_success()
        else:
            self._policy.record_failure()

        verification = self._verify_execution(exec_result)
        status: AgentStatus = "executed" if (exec_result.success and verification.verified) else "error"

        return AgentStepOutcome(
            status=status,
            message=exec_result.message if status == "executed" else verification.reason,
            tier_used=tier_used,
            action=effective_action,
            policy=decision,
            execution=exec_result,
            verification=verification,
            metrics=self._build_metrics(
                total_start=total_start,
                reflex_ms=reflex_ms,
                capture_ms=capture_ms,
                inference_ms=inference_ms,
                execution_ms=exec_result.latency_ms,
            ),
        )

    def _verify_execution(self, exec_result: ExecutionResult) -> VerificationResult:
        verify_start = time.perf_counter()
        if self._kill_switch.is_triggered():
            return VerificationResult(
                verified=False,
                reason="Kill switch activated during or immediately after execution",
                latency_ms=round((time.perf_counter() - verify_start) * 1000.0, 2),
            )
        if not exec_result.success or not exec_result.executed:
            return VerificationResult(
                verified=False,
                reason=exec_result.error or exec_result.message,
                latency_ms=round((time.perf_counter() - verify_start) * 1000.0, 2),
            )
        return VerificationResult(
            verified=True,
            reason="Input dispatch completed without errors and kill switch remains inactive",
            latency_ms=round((time.perf_counter() - verify_start) * 1000.0, 2),
        )

    def _build_metrics(
        self,
        *,
        total_start: float,
        reflex_ms: float = 0.0,
        capture_ms: float = 0.0,
        inference_ms: float = 0.0,
        execution_ms: float = 0.0,
    ) -> RuntimeMetrics:
        gpu = get_gpu_memory_mb() if (self._include_gpu_metrics and inference_ms > 0) else None
        return RuntimeMetrics(
            reflex_ms=reflex_ms,
            capture_ms=capture_ms,
            inference_ms=inference_ms,
            execution_ms=execution_ms,
            total_ms=round((time.perf_counter() - total_start) * 1000.0, 2),
            ram_mb=get_process_memory_mb(),
            vram_used_mb=gpu[0] if gpu else None,
            vram_total_mb=gpu[1] if gpu else None,
        )
