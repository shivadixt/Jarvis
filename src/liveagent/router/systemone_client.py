"""Client for Ollama's System One API (`POST /v1/systemone`) used by Layer 4."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from liveagent.config import AppSettings

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MAX_STATE_BYTES = 64 * 1024  # Ollama /v1/systemone text+schema limit (64 KiB).

QuestionType = Literal["choice", "noul", "score"]


class SystemOneError(RuntimeError):
    """Base error for Ollama System One decision client failures."""


class SystemOnePrivacyError(SystemOneError):
    """Raised when a non-loopback endpoint is configured while local_only=True."""


class SystemOneUnavailableError(SystemOneError):
    """Raised when Ollama /v1/systemone is unreachable or times out."""


class SystemOneModelMissingError(SystemOneError):
    """Raised when the configured decision model is not pulled locally."""


class SystemOneOutputError(SystemOneError):
    """Raised when the decision API returns malformed data or invalid input bounds."""


@dataclass(frozen=True, slots=True)
class ChoiceQuestion:
    """Typed multiple-choice question for /v1/systemone."""

    instructions: str
    criteria: Mapping[str, str]

    def to_payload(self) -> dict[str, Any]:
        if len(self.criteria) < 2:
            raise SystemOneOutputError("ChoiceQuestion requires at least two criteria options")
        return {
            "type": "choice",
            "instructions": self.instructions,
            "criteria": dict(self.criteria),
        }


@dataclass(frozen=True, slots=True)
class NoulQuestion:
    """Typed yes/no question (`noul`) for /v1/systemone."""

    instructions: str
    true_criteria: str = "Yes, the statement holds."
    false_criteria: str = "No, the statement does not hold."

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "noul",
            "instructions": self.instructions,
            "criteria": {
                "true": self.true_criteria,
                "false": self.false_criteria,
            },
        }


@dataclass(frozen=True, slots=True)
class ScoreQuestion:
    """Typed scalar scoring question for /v1/systemone (2-10 ordered level descriptions)."""

    instructions: str
    criteria: Sequence[str]

    def to_payload(self) -> dict[str, Any]:
        if isinstance(self.criteria, (str, bytes)) or not (2 <= len(self.criteria) <= 10):
            raise SystemOneOutputError("ScoreQuestion requires an array of 2 to 10 criteria levels")
        return {
            "type": "score",
            "instructions": self.instructions,
            "criteria": list(self.criteria),
        }


TypedQuestion = ChoiceQuestion | NoulQuestion | ScoreQuestion


@dataclass(frozen=True, slots=True)
class SystemOneAnswer:
    """Normalized answer extracted from /v1/systemone."""

    question_type: str
    choice: str | None = None
    answer_bool: bool | None = None
    score: float | None = None
    confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SystemOneResult:
    """Complete result from one non-streaming /v1/systemone call."""

    model: str
    answers: dict[str, SystemOneAnswer]
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


def _clamp_prob(raw: Any) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, val))


def _parse_answer(raw: Any) -> SystemOneAnswer:
    if not isinstance(raw, dict):
        raise SystemOneOutputError("Decision answer entry must be a JSON object")
    q_type = str(raw.get("type", "")).lower()
    raw_probs = raw.get("probabilities")
    probs = (
        {str(k): _clamp_prob(v) for k, v in raw_probs.items()}
        if isinstance(raw_probs, dict)
        else {}
    )
    if q_type == "choice":
        choice = str(raw["choice"]) if raw.get("choice") is not None else None
        conf = _clamp_prob(raw.get("confidence", probs.get(choice or "", 0.0)))
        return SystemOneAnswer(
            question_type="choice",
            choice=choice,
            confidence=conf,
            probabilities=probs,
        )
    if q_type == "noul":
        noul_val = raw.get("noul")
        if noul_val is None:
            noul_val = raw.get("answer")
        if isinstance(noul_val, bool):
            bool_val: bool | None = noul_val
            conf = _clamp_prob(raw.get("probability", raw.get("confidence", 1.0 if noul_val else 0.0)))
        elif isinstance(noul_val, (int, float)):
            p_true = _clamp_prob(noul_val)
            bool_val = p_true >= 0.5
            conf = _clamp_prob(raw.get("confidence", p_true if bool_val else 1.0 - p_true))
            probs = probs or {"true": p_true, "false": 1.0 - p_true}
        else:
            raw_choice = str(raw.get("choice", "")).lower()
            if raw_choice in {"true", "false"}:
                bool_val = raw_choice == "true"
                conf = _clamp_prob(raw.get("confidence", probs.get(raw_choice, 0.0)))
            else:
                bool_val = None
                conf = _clamp_prob(raw.get("probability", raw.get("confidence", 0.0)))
        return SystemOneAnswer(
            question_type="noul",
            answer_bool=bool_val,
            confidence=conf,
            probabilities=probs,
        )
    if q_type == "score":
        score_raw = raw.get("score")
        score_val = float(score_raw) if isinstance(score_raw, (int, float)) else None
        return SystemOneAnswer(
            question_type="score",
            score=score_val,
            confidence=_clamp_prob(raw.get("confidence", 0.0)),
            probabilities=probs,
        )
    raise SystemOneOutputError(f"Unsupported /v1/systemone answer type '{q_type}'")


class SystemOneClient:
    """Loopback-enforced client for Ollama `/v1/systemone` decision models."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._enforce_local_endpoint()
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=settings.ollama_base_url,
            timeout=httpx.Timeout(settings.decision_router_timeout_seconds, connect=3.0),
            trust_env=not settings.local_only,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> SystemOneClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _enforce_local_endpoint(self) -> None:
        if self._settings.local_only:
            host = urlparse(self._settings.ollama_base_url).hostname
            if host not in _LOCAL_HOSTS:
                raise SystemOnePrivacyError(
                    "Refusing non-local /v1/systemone endpoint while local_only=True"
                )

    def is_model_installed(self) -> tuple[bool, bool, str | None]:
        """Return (server_reachable, decision_model_installed, error_or_none)."""
        self._enforce_local_endpoint()
        try:
            resp = self._client.get("/api/tags", timeout=3.0)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            return False, False, str(exc)

        target = self._settings.decision_router_model
        names = {
            str(item.get("name", ""))
            for item in data.get("models", [])
            if isinstance(item, dict)
        }
        installed = target in names or f"{target}:latest" in names
        return True, installed, None

    def unload_model(self) -> bool:
        """Unload the decision model from VRAM via keep_alive=0."""
        self._enforce_local_endpoint()
        payload = {
            "model": self._settings.decision_router_model,
            "messages": [],
            "stream": False,
            "keep_alive": 0,
        }
        try:
            resp = self._client.post("/api/chat", json=payload, timeout=5.0)
            resp.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    def ask(
        self,
        state: str,
        questions: Mapping[str, TypedQuestion],
        *,
        keep_alive: str | None = None,
    ) -> SystemOneResult:
        """Send one structured decision evaluation request to `/v1/systemone`."""
        self._enforce_local_endpoint()
        if not questions:
            raise SystemOneOutputError("At least one decision question is required")
        state_bytes = state.encode("utf-8")
        if len(state_bytes) > _MAX_STATE_BYTES:
            raise SystemOneOutputError(
                f"Decision state ({len(state_bytes)} bytes) exceeds 64 KiB /v1/systemone limit"
            )

        body: dict[str, Any] = {
            "model": self._settings.decision_router_model,
            "state": state,
            "questions": {name: q.to_payload() for name, q in questions.items()},
        }
        if keep_alive is not None:
            body["keep_alive"] = keep_alive

        start = time.perf_counter()
        try:
            resp = self._client.post("/v1/systemone", json=body)
        except httpx.ConnectError as exc:
            raise SystemOneUnavailableError(
                f"Cannot reach local Ollama /v1/systemone at {self._settings.ollama_base_url}"
            ) from exc
        except httpx.TimeoutException as exc:
            raise SystemOneUnavailableError(
                f"/v1/systemone timed out after {self._settings.decision_router_timeout_seconds}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise SystemOneUnavailableError(f"/v1/systemone HTTP error: {exc}") from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        if resp.status_code == 404:
            raise SystemOneModelMissingError(
                f"Decision model '{self._settings.decision_router_model}' not found. "
                f"Pull manually only if benchmarks justify it: ollama pull {self._settings.decision_router_model}"
            )
        if resp.status_code >= 400:
            raise SystemOneUnavailableError(f"/v1/systemone returned HTTP {resp.status_code}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise SystemOneOutputError("/v1/systemone returned invalid JSON") from exc

        raw_answers = data.get("answers")
        if not isinstance(raw_answers, dict):
            raise SystemOneOutputError("/v1/systemone response missing 'answers' object")

        parsed_answers = {str(k): _parse_answer(v) for k, v in raw_answers.items()}
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        logger.debug(
            "SystemOne decision ok (model=%s, questions=%d, latency_ms=%.2f)",
            self._settings.decision_router_model,
            len(parsed_answers),
            elapsed_ms,
        )
        return SystemOneResult(
            model=str(data.get("model", self._settings.decision_router_model)),
            answers=parsed_answers,
            latency_ms=elapsed_ms,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
        )
