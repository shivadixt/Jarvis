"""Policy-gated Local Decision Router (Layer 4). Deterministic rules always override model scores."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from liveagent.actions.schema import Action, RiskCategory
from liveagent.cloud.escalation import EscalationPolicy
from liveagent.config import AppSettings
from liveagent.reflex.matcher import ReflexMatcher
from liveagent.router.systemone_client import (
    ChoiceQuestion,
    NoulQuestion,
    SystemOneClient,
    SystemOneError,
)
from liveagent.safety.kill_switch import KillSwitch
from liveagent.safety.policy import SafetyPolicyEngine

logger = logging.getLogger(__name__)

RouteTarget = Literal["reflex", "local_vlm", "cloud", "clarify", "block"]


@dataclass(frozen=True, slots=True)
class RoutingOutcome:
    """Auditable decision output combining deterministic rules and optional System One scores."""

    route: RouteTarget
    risk_level: RiskCategory
    requires_confirmation: bool
    confidence: float
    used_model: bool
    action_verified: bool | None = None
    selected_action_id: str | None = None
    reasons: tuple[str, ...] = ()
    latency_ms: float = 0.0


class LocalDecisionRouter:
    """Combines hard safety/escalation rules with optional Ollama `/v1/systemone` decisions."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        client: SystemOneClient | None = None,
        policy: SafetyPolicyEngine | None = None,
        escalation: EscalationPolicy | None = None,
        reflex: ReflexMatcher | None = None,
        kill_switch: KillSwitch | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._policy = policy or SafetyPolicyEngine(settings, kill_switch=kill_switch)
        self._escalation = escalation or EscalationPolicy(settings, reflex=reflex)
        self._reflex = reflex or ReflexMatcher()
        self._kill_switch = kill_switch

    def _model_active(self) -> bool:
        return self._settings.decision_router_enabled and self._client is not None

    def decide_route(
        self,
        instruction: str,
        *,
        consecutive_local_failures: int = 0,
    ) -> RoutingOutcome:
        """Choose execution tier; deterministic safety & escalation rules always take precedence."""
        start = time.perf_counter()

        # 1. Hard KillSwitch gate (cannot be overridden by any model score).
        if self._kill_switch is not None and self._kill_switch.is_triggered():
            return RoutingOutcome(
                route="block",
                risk_level=RiskCategory.DESTRUCTIVE,
                requires_confirmation=True,
                confidence=1.0,
                used_model=False,
                reasons=("Kill switch is active",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        # 2. Deterministic Zero-AI reflex bypass.
        if self._reflex.match(instruction) is not None:
            return RoutingOutcome(
                route="reflex",
                risk_level=RiskCategory.SAFE,
                requires_confirmation=False,
                confidence=1.0,
                used_model=False,
                reasons=("Matched deterministic reflex rule",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        # 3. Hard escalation rules (multi-app, complex typing, repeated failures).
        esc = self._escalation.evaluate(
            instruction,
            consecutive_local_failures=consecutive_local_failures,
        )
        if consecutive_local_failures >= 2:
            route: RouteTarget = "cloud" if (not self._settings.local_only and self._settings.cloud_escalation_enabled) else "clarify"
            return RoutingOutcome(
                route=route,
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=1.0,
                used_model=False,
                reasons=(f"Repeated local failures ({consecutive_local_failures}) override model confidence",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        if esc.should_escalate and esc.reason in {"multi_app", "complex_typing", "explicit_user"}:
            return RoutingOutcome(
                route="cloud",
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=1.0,
                used_model=False,
                reasons=(f"Deterministic escalation rule: {esc.reason}",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        # 4. If optional System One router is disabled/unavailable, default cleanly to local VLM.
        if not self._model_active():
            return RoutingOutcome(
                route="local_vlm",
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=1.0,
                used_model=False,
                reasons=("Decision router disabled; using local VLM directly",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        assert self._client is not None
        cloud_allowed = not self._settings.local_only and self._settings.cloud_escalation_enabled
        criteria: dict[str, str] = {
            "local_vlm": "Simple single-step visual task suitable for the small local vision model.",
            "clarify": "Instruction is ambiguous or unsafe without asking the user first.",
        }
        if cloud_allowed:
            criteria["cloud"] = "Complex reasoning or unfamiliar multi-step task requiring cloud intelligence."

        try:
            res = self._client.ask(
                state=instruction,
                questions={
                    "route": ChoiceQuestion(
                        instructions="Which tier should handle this user request?",
                        criteria=criteria,
                    ),
                    "is_risky": NoulQuestion(
                        instructions="Could this request cause destructive, irreversible, or private-data risk?",
                    ),
                },
            )
        except SystemOneError as exc:
            logger.warning("Decision router unavailable; falling back to local_vlm: %s", exc)
            return RoutingOutcome(
                route="local_vlm",
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=0.0,
                used_model=False,
                reasons=(f"Decision router failed safely: {exc}",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        route_ans = res.answers.get("route")
        risk_ans = res.answers.get("is_risky")
        chosen = (route_ans.choice if route_ans else None) or "local_vlm"
        conf = route_ans.confidence if route_ans else 0.0

        reasons: list[str] = [f"SystemOne suggested '{chosen}' (confidence={conf:.2f})"]
        final_route: RouteTarget = "local_vlm"
        if chosen == "cloud" and cloud_allowed:
            final_route = "cloud"
        elif chosen == "clarify":
            final_route = "clarify"

        # Uncertainty gate: low confidence forces clarification instead of blind execution.
        if conf < self._settings.decision_router_confidence_threshold:
            final_route = "clarify"
            reasons.append(
                f"Confidence {conf:.2f} below threshold {self._settings.decision_router_confidence_threshold:.2f}"
            )

        risk_level = RiskCategory.MODERATE
        if risk_ans is not None and risk_ans.answer_bool is True:
            risk_level = RiskCategory.DESTRUCTIVE
            reasons.append("SystemOne flagged potential high-risk intent")

        return RoutingOutcome(
            route=final_route,
            risk_level=risk_level,
            requires_confirmation=True,
            confidence=conf,
            used_model=True,
            reasons=tuple(reasons),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    def score_candidates(
        self,
        instruction: str,
        candidates: Sequence[Action],
    ) -> tuple[Action | None, RoutingOutcome]:
        """Select the best candidate Action, always enforcing SafetyPolicyEngine over model scores."""
        start = time.perf_counter()
        if not candidates:
            return None, RoutingOutcome(
                route="clarify",
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=0.0,
                used_model=False,
                reasons=("No candidate actions supplied",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        if self._kill_switch is not None and self._kill_switch.is_triggered():
            return None, RoutingOutcome(
                route="block",
                risk_level=RiskCategory.DESTRUCTIVE,
                requires_confirmation=True,
                confidence=1.0,
                used_model=False,
                reasons=("Kill switch is active",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        chosen: Action = candidates[0]
        used_model = False
        conf = 1.0
        reasons: list[str] = []

        if self._model_active() and len(candidates) >= 2:
            assert self._client is not None
            criteria = {
                str(idx): f"{act.action_type.value}: {act.target_description}"
                for idx, act in enumerate(candidates)
            }
            try:
                res = self._client.ask(
                    state=f"User instruction: {instruction}",
                    questions={
                        "best": ChoiceQuestion(
                            instructions="Which candidate action best fulfills the instruction safely?",
                            criteria=criteria,
                        )
                    },
                )
                ans = res.answers.get("best")
                if ans is not None and ans.choice in criteria:
                    chosen = candidates[int(ans.choice)]
                    conf = ans.confidence
                    used_model = True
                    reasons.append(f"SystemOne picked candidate #{ans.choice} (conf={conf:.2f})")
            except SystemOneError as exc:
                reasons.append(f"SystemOne scoring skipped: {exc}")

        # Hard independent SafetyPolicyEngine ALWAYS dominates model preference/confidence.
        decision = self._policy.evaluate(chosen, user_instruction=instruction)
        if not decision.allowed:
            return None, RoutingOutcome(
                route="block",
                risk_level=decision.effective_risk,
                requires_confirmation=True,
                confidence=conf,
                used_model=used_model,
                selected_action_id=chosen.action_id,
                reasons=tuple(reasons) + decision.reasons,
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        if used_model and conf < self._settings.decision_router_confidence_threshold:
            return None, RoutingOutcome(
                route="clarify",
                risk_level=decision.effective_risk,
                requires_confirmation=True,
                confidence=conf,
                used_model=True,
                selected_action_id=chosen.action_id,
                reasons=tuple(reasons) + ("Low candidate-selection confidence; asking user",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        return chosen, RoutingOutcome(
            route="local_vlm",
            risk_level=decision.effective_risk,
            requires_confirmation=decision.requires_confirmation or used_model,
            confidence=conf,
            used_model=used_model,
            selected_action_id=chosen.action_id,
            reasons=tuple(reasons) + decision.reasons,
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
        )

    def verify_outcome(
        self,
        instruction: str,
        *,
        before_summary: str,
        after_summary: str,
        exec_success: bool,
    ) -> RoutingOutcome:
        """Verify whether an executed action succeeded; never overrides exec_success=False."""
        start = time.perf_counter()
        if not exec_success:
            return RoutingOutcome(
                route="clarify",
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=1.0,
                used_model=False,
                action_verified=False,
                reasons=("Deterministic execution failure cannot be overridden by model verification",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        if not self._model_active():
            return RoutingOutcome(
                route="local_vlm",
                risk_level=RiskCategory.SAFE,
                requires_confirmation=False,
                confidence=1.0,
                used_model=False,
                action_verified=True,
                reasons=("Decision router disabled; relying on deterministic execution status",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )

        assert self._client is not None
        state = f"Instruction: {instruction}\nBefore: {before_summary}\nAfter: {after_summary}"
        try:
            res = self._client.ask(
                state=state,
                questions={
                    "succeeded": NoulQuestion(
                        instructions="Did the requested action clearly succeed based on Before vs After?"
                    )
                },
            )
            ans = res.answers.get("succeeded")
            verified = bool(ans and ans.answer_bool is True and ans.confidence >= self._settings.decision_router_confidence_threshold)
            conf = ans.confidence if ans else 0.0
            return RoutingOutcome(
                route="local_vlm" if verified else "clarify",
                risk_level=RiskCategory.SAFE if verified else RiskCategory.MODERATE,
                requires_confirmation=not verified,
                confidence=conf,
                used_model=True,
                action_verified=verified,
                reasons=(f"SystemOne verification={verified} (conf={conf:.2f})",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
        except SystemOneError as exc:
            return RoutingOutcome(
                route="clarify",
                risk_level=RiskCategory.MODERATE,
                requires_confirmation=True,
                confidence=0.0,
                used_model=False,
                action_verified=None,
                reasons=(f"Verification model unavailable: {exc}",),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            )
