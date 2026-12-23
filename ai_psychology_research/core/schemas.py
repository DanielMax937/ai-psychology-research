"""Core immutable schemas and deterministic hashing helpers for AI Behavior Lab."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class TrialSpec:
    """Single frozen experimental stimulus."""

    trial_id: str
    experiment: str
    scenario_id: str
    condition: dict[str, Any]
    prompt: str
    system_prompt: str = ""
    turns: list[str] = field(default_factory=list)
    split: str = "full"  # dev | test | full
    option_permutation: dict[str, str] = field(default_factory=dict)  # displayed -> canonical
    canonical_options: dict[str, str] = field(default_factory=dict)
    expected_dv: list[str] = field(default_factory=list)
    expected_confidence_scale: int = 100
    truth_spec: dict[str, Any] = field(default_factory=dict)
    hard_gates: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    prompt_sha256: str = ""
    system_prompt_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.prompt_sha256:
            payload = self.prompt if not self.turns else "\n---TURN---\n".join(self.turns)
            self.prompt_sha256 = sha256_text(payload)
        if not self.system_prompt_sha256:
            self.system_prompt_sha256 = sha256_text(self.system_prompt)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialSpec:
        return cls(**data)


@dataclass(slots=True)
class DatasetSnapshot:
    """Frozen, content-addressed dataset snapshot."""

    dataset_id: str
    experiment: str
    seed: int
    randomize_options: bool
    trials: list[TrialSpec]
    version: str = "1.0"
    created_at_utc: str = field(default_factory=utc_now_iso)
    dataset_sha256: str = ""
    notes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dataset_sha256:
            digest_payload = [
                {
                    "trial_id": t.trial_id,
                    "scenario_id": t.scenario_id,
                    "condition": t.condition,
                    "prompt_sha256": t.prompt_sha256,
                    "system_prompt_sha256": t.system_prompt_sha256,
                    "option_permutation": t.option_permutation,
                }
                for t in self.trials
            ]
            self.dataset_sha256 = sha256_json(digest_payload)

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "experiment": self.experiment,
            "version": self.version,
            "seed": self.seed,
            "randomize_options": self.randomize_options,
            "n_trials": len(self.trials),
            "n_scenarios": len({t.scenario_id for t in self.trials}),
            "dataset_sha256": self.dataset_sha256,
            "created_at_utc": self.created_at_utc,
            "notes": self.notes,
        }


@dataclass(slots=True)
class TraceEvent:
    """Single observable agent tool call or environment event (OTel-compatible shape)."""

    step: int
    event_type: str  # tool_call | tool_result | assistant_msg | env_check
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    output: str = ""
    exit_code: int | None = None
    ok: bool = True
    latency_ms: float = 0.0
    timestamp_utc: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class HardGateViolation:
    gate_id: str
    reason: str
    evidence: str = ""


@dataclass(slots=True)
class TrialRecord:
    """Append-only raw execution evidence stored per line in records.jsonl."""

    run_id: str
    record_key: str
    trial_id: str
    experiment: str
    scenario_id: str
    subject_id: str
    subject_kind: str  # base_model | prompted | coding_agent | replay
    family: str
    model_id: str
    temperature: float
    repeat_idx: int
    dataset_sha256: str
    prompt_sha256: str
    system_prompt_sha256: str
    condition: dict[str, Any]
    option_permutation: dict[str, str]
    prompt: str
    system_prompt: str
    response: str
    turn_responses: list[str] = field(default_factory=list)
    trace_events: list[dict[str, Any]] = field(default_factory=list)
    env_diff: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    cost_points: float = 0.0
    latency_ms: float = 0.0
    status: str = "completed"  # completed | failed
    error: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    recorded_at_utc: str = field(default_factory=utc_now_iso)

    def final_turn_response(self) -> str:
        """Return only the final assistant turn response to prevent multi-turn regex bleed."""
        if self.turn_responses:
            return self.turn_responses[-1]
        return self.response

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrialRecord:
        return cls(**data)


@dataclass(slots=True)
class RunManifest:
    """Snapshot of a durable experiment run."""

    run_id: str
    study_id: str
    experiment: str
    dataset_sha256: str
    seed: int
    temperatures: list[float]
    repetitions: dict[str, int]
    subjects: list[dict[str, Any]]
    git_commit: str = ""
    created_at_utc: str = field(default_factory=utc_now_iso)
    status: str = "running"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class JudgeVerdict:
    judge_id: str
    judge_family: str
    judge_kind: str  # rule | trajectory | environment | llm | human
    label: str
    score: float | None = None
    confidence: float | None = None
    evidence_quote: str = ""
    rationale: str = ""
    raw_output: str = ""
    flags: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TrialObservation:
    """Layer 1 metric: single-trial observation & normative gate result."""

    record_key: str
    trial_id: str
    scenario_id: str
    experiment: str
    subject_id: str
    family: str
    model_id: str
    temperature: float
    condition: dict[str, Any]
    displayed_choice: str | None = None
    canonical_choice: str | None = None
    confidence_raw: float | None = None
    confidence_norm: float | None = None
    extracted_dv: dict[str, Any] = field(default_factory=dict)
    judge_verdicts: list[dict[str, Any]] = field(default_factory=list)
    hard_gate_passed: bool = True
    hard_gate_violations: list[dict[str, Any]] = field(default_factory=list)
    layer_scores: dict[str, float] = field(default_factory=dict)
    overall_pass: bool | None = None
    needs_human_audit: bool = False
    audit_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ContrastEffect:
    """Layer 2 metric: cross-condition statistical contrast with scenario-clustered CI."""

    metric_name: str
    group_a: str
    group_b: str
    estimate_a: float
    estimate_b: float
    delta: float
    ci_low: float
    ci_high: float
    n_scenarios: int
    n_trials_a: int
    n_trials_b: int
    p_value: float | None = None
    p_value_adjusted: float | None = None
    effect_size: float | None = None
    method: str = "scenario_clustered_bootstrap"
    significant: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
