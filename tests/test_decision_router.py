"""Focused tests for Layer 4 Ollama /v1/systemone client and policy-gated LocalDecisionRouter."""

from __future__ import annotations

import json
import subprocess
import sys

import httpx
import pytest

from liveagent.actions.schema import (
    Action,
    ActionMetadata,
    ActionType,
    RiskCategory,
    SourceTier,
    StructuredTarget,
)
from liveagent.cli import main as cli_main
from liveagent.config import AppSettings
from liveagent.router import (
    ChoiceQuestion,
    LocalDecisionRouter,
    NoulQuestion,
    ScoreQuestion,
    SystemOneClient,
    SystemOneModelMissingError,
    SystemOneOutputError,
    SystemOnePrivacyError,
    SystemOneUnavailableError,
)
from liveagent.safety.kill_switch import KillSwitch


def _meta() -> ActionMetadata:
    return ActionMetadata(source_tier=SourceTier.LOCAL_VLM, provider="test")


def _enabled_settings(**overrides: object) -> AppSettings:
    defaults: dict[str, object] = {
        "decision_router_enabled": True,
        "decision_router_model": "d1-omni",
        "decision_router_confidence_threshold": 0.70,
    }
    defaults.update(overrides)
    return AppSettings(**defaults)  # type: ignore[arg-type]


def test_systemone_client_payload_parsing_limits_and_privacy() -> None:
    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/systemone":
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "model": "d1-omni",
                    "answers": {
                        "route": {
                            "type": "choice",
                            "choice": "local_vlm",
                            "probabilities": {"local_vlm": 0.91, "clarify": 0.09},
                            "confidence": 0.91,
                        },
                        "risk": {"type": "noul", "noul": 0.12},
                        "quality": {
                            "type": "score",
                            "score": 0.85,
                            "legend": {"0": "Ambiguous", "1": "Clear"},
                            "confidence": 0.88,
                        },
                    },
                    "usage": {"input_tokens": 90, "output_tokens": 1},
                },
            )
        return httpx.Response(404)

    settings = _enabled_settings()
    http_client = httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(handler))
    client = SystemOneClient(settings, client=http_client)

    res = client.ask(
        state="Click the Settings gear icon",
        questions={
            "route": ChoiceQuestion("Pick tier", {"local_vlm": "Local", "clarify": "Ask user"}),
            "risk": NoulQuestion("Is this destructive?"),
            "quality": ScoreQuestion("Clarity score", ["Ambiguous", "Clear"]),
        },
    )
    assert seen_payloads[0]["model"] == "d1-omni"
    assert res.answers["route"].choice == "local_vlm"
    assert res.answers["route"].confidence == pytest.approx(0.91)
    assert res.answers["risk"].answer_bool is False
    assert res.answers["risk"].confidence == pytest.approx(0.88)
    assert res.answers["risk"].probabilities["true"] == pytest.approx(0.12)
    assert res.answers["quality"].score == pytest.approx(0.85)
    assert seen_payloads[0]["questions"]["quality"]["criteria"] == ["Ambiguous", "Clear"]  # type: ignore[index]
    assert res.input_tokens == 90

    # ScoreQuestion rejects invalid array lengths (must be 2-10 levels)
    with pytest.raises(SystemOneOutputError, match="2 to 10"):
        client.ask(state="hi", questions={"q": ScoreQuestion("Too short", ["Only one"])})

    # 64 KiB payload cap enforced
    with pytest.raises(SystemOneOutputError, match="64 KiB"):
        client.ask(state="x" * (65 * 1024), questions={"risk": NoulQuestion("Test?")})

    # Proxy env disabled when local_only=True
    with SystemOneClient(settings) as real_client:
        assert real_client._client._trust_env is False

    # Non-loopback URL rejected under local_only=True
    remote_copy = AppSettings(local_only=False, ollama_base_url="https://remote.example.com").model_copy(
        update={"local_only": True}
    )
    with pytest.raises(SystemOnePrivacyError):
        SystemOneClient(remote_copy)


def test_systemone_errors_handled_cleanly() -> None:
    settings = _enabled_settings()

    missing = SystemOneClient(
        settings,
        client=httpx.Client(
            base_url=settings.ollama_base_url,
            transport=httpx.MockTransport(lambda _: httpx.Response(404)),
        ),
    )
    with pytest.raises(SystemOneModelMissingError, match="d1-omni"):
        missing.ask("hi", {"r": NoulQuestion("ok?")})

    down = SystemOneClient(
        settings,
        client=httpx.Client(
            base_url=settings.ollama_base_url,
            transport=httpx.MockTransport(lambda _: (_ for _ in ()).throw(httpx.ConnectError("refused"))),
        ),
    )
    with pytest.raises(SystemOneUnavailableError):
        down.ask("hi", {"r": NoulQuestion("ok?")})


def test_hard_rules_always_override_model_confidence() -> None:
    # Model tries to claim 0.99 confidence to stay local & safe
    def overconfident_safe(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "d1-omni",
                "answers": {
                    "route": {"type": "choice", "choice": "local_vlm", "confidence": 0.99},
                    "is_risky": {"type": "noul", "answer": False, "probability": 0.01},
                    "best": {"type": "choice", "choice": "0", "confidence": 0.99},
                    "succeeded": {"type": "noul", "answer": True, "probability": 0.99},
                },
            },
        )

    settings = _enabled_settings(local_only=False, cloud_escalation_enabled=True)
    client = SystemOneClient(
        settings,
        client=httpx.Client(
            base_url=settings.ollama_base_url,
            transport=httpx.MockTransport(overconfident_safe),
        ),
    )
    ks = KillSwitch()
    router = LocalDecisionRouter(settings, client=client, kill_switch=ks)

    # 1. Reflex stays local without calling model
    reflex_out = router.decide_route("open a new tab")
    assert reflex_out.route == "reflex"
    assert reflex_out.used_model is False

    # 2. Repeated local failures override model confidence
    fail_out = router.decide_route("click weird button", consecutive_local_failures=2)
    assert fail_out.route == "cloud"
    assert fail_out.used_model is False

    # 3. Destructive candidate still requires confirmation + DESTRUCTIVE even at 0.99 confidence
    delete_action = Action(
        action_type=ActionType.CLICK,
        target_description="Click button",
        target=StructuredTarget(role="button", name="Delete Account"),
        risk_category=RiskCategory.SAFE,
        requires_confirmation=False,
        metadata=_meta(),
    )
    safe_action = Action(
        action_type=ActionType.WAIT,
        target_description="Wait",
        wait_seconds=1.0,
        metadata=_meta(),
    )
    chosen, score_out = router.score_candidates("do something", [delete_action, safe_action])
    assert chosen is delete_action
    assert score_out.risk_level == RiskCategory.DESTRUCTIVE
    assert score_out.requires_confirmation is True

    # 4. exec_success=False CANNOT be overridden by model saying succeeded=true (0.99)
    ver_fail = router.verify_outcome(
        "click Save",
        before_summary="unsaved",
        after_summary="unsaved",
        exec_success=False,
    )
    assert ver_fail.action_verified is False
    assert ver_fail.used_model is False

    # 5. KillSwitch overrides everything
    ks.trigger("stop")
    blocked = router.decide_route("click ok")
    assert blocked.route == "block"
    assert blocked.used_model is False


def test_low_confidence_triggers_clarify_and_disabled_router_skips_http() -> None:
    def uncertain(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "d1-omni",
                "answers": {
                    "route": {"type": "choice", "choice": "local_vlm", "confidence": 0.42},
                    "is_risky": {"type": "noul", "answer": False, "probability": 0.2},
                },
            },
        )

    settings = _enabled_settings()
    client = SystemOneClient(
        settings,
        client=httpx.Client(base_url=settings.ollama_base_url, transport=httpx.MockTransport(uncertain)),
    )
    outcome = LocalDecisionRouter(settings, client=client).decide_route("click the thing")
    assert outcome.route == "clarify"
    assert outcome.used_model is True
    assert outcome.confidence == pytest.approx(0.42)

    # Disabled router never calls client
    disabled = LocalDecisionRouter(
        AppSettings(decision_router_enabled=False),
        client=SystemOneClient(
            AppSettings(decision_router_enabled=False),
            client=httpx.Client(
                base_url="http://localhost:11434",
                transport=httpx.MockTransport(lambda _: (_ for _ in ()).throw(AssertionError("Must not call HTTP"))),
            ),
        ),
    )
    off_out = disabled.decide_route("click settings icon")
    assert off_out.route == "local_vlm"
    assert off_out.used_model is False


def test_router_status_cli_and_reflex_isolation(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["--router-status"]) == 0
    out = capsys.readouterr().out
    assert "Router enabled: False" in out
    assert "d1-omni" in out

    probe = "\n".join([
        "import sys",
        "from liveagent.reflex import ReflexMatcher",
        "assert ReflexMatcher().match('open a new tab') is not None",
        "for mod in ('httpx', 'mss', 'playwright', 'pywinauto', 'google', 'liveagent.router.systemone_client'):",
        "    assert mod not in sys.modules, f'Unexpected import: {mod}'",
    ])
    completed = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
