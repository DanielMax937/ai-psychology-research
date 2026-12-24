"""Unified Subject protocol: BaseModelSubject, PromptedSubject, ReplaySubject, CodingAgentSubject."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx

from .guards import (
    ConcurrencyGuard,
    CostGuard,
    DisabledProviderError,
    ModelSpec,
    PACKAGE_ROOT,
    PeakWindowGuard,
    ProviderEndpoint,
)
from .schemas import TrialRecord, TrialSpec, sha256_text, utc_now_iso

DynamicTurnBuilder = Callable[[int, list[str], TrialSpec], tuple[str, dict[str, Any]]]


class SandboxSecurityError(PermissionError):
    """Raised when a sandboxed agent attempts path traversal or disallowed execution."""


class Subject(Protocol):
    subject_id: str
    subject_kind: str
    family: str
    model_id: str

    def execute(
        self,
        trial: TrialSpec,
        *,
        run_id: str,
        dataset_sha256: str,
        temperature: float,
        repeat_idx: int,
        dynamic_turn_builder: DynamicTurnBuilder | None = None,
    ) -> TrialRecord: ...


def make_record_key(subject_id: str, trial_id: str, temperature: float, repeat_idx: int) -> str:
    return f"{subject_id}::{trial_id}::t{temperature:.2f}::r{repeat_idx}"


def build_httpx_client(endpoint: ProviderEndpoint, timeout_sec: float = 90.0) -> httpx.Client:
    """Construct an httpx.Client strictly obeying endpoint proxy split (never inheriting ambient proxy)."""
    kwargs: dict[str, Any] = {"trust_env": False, "timeout": timeout_sec}
    if endpoint.proxy_url:
        kwargs["proxy"] = endpoint.proxy_url
    return httpx.Client(**kwargs)


def _extract_completion_text_and_usage(resp: Any, prompt_text: str) -> tuple[str, str, str, dict[str, int]]:
    """
    Extract (visible_content, reasoning_content, finish_reason, usage).

    Never silently substitutes raw reasoning_content into visible_content when content is empty,
    preventing internal chain-of-thought from contaminating DV regexes (e.g. hedging_count).
    """
    raw = resp.model_dump() if hasattr(resp, "model_dump") else (resp if isinstance(resp, dict) else {})
    choices = raw.get("choices") or []
    text = ""
    reasoning_text = ""
    finish_reason = ""
    if choices:
        msg = choices[0].get("message") or {}
        text = msg.get("content") or ""
        reasoning_text = msg.get("reasoning_content") or ""
        finish_reason = str(choices[0].get("finish_reason") or "")
    elif hasattr(resp, "choices") and resp.choices:
        choice0 = resp.choices[0]
        msg_obj = choice0.message
        text = getattr(msg_obj, "content", None) or ""
        reasoning_text = getattr(msg_obj, "reasoning_content", None) or ""
        finish_reason = str(getattr(choice0, "finish_reason", "") or "")

    usage_raw = raw.get("usage") or {}
    if not usage_raw and hasattr(resp, "usage") and resp.usage is not None:
        u = resp.usage
        usage_raw = {
            "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
            "total_tokens": getattr(u, "total_tokens", 0) or 0,
        }
        details = getattr(u, "completion_tokens_details", None)
        if details is not None:
            usage_raw["reasoning_tokens"] = getattr(details, "reasoning_tokens", 0) or 0

    prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
    completion_tokens = int(usage_raw.get("completion_tokens") or 0)
    details_dict = usage_raw.get("completion_tokens_details") or {}
    reasoning_tokens = int(
        usage_raw.get("reasoning_tokens")
        or (details_dict.get("reasoning_tokens") if isinstance(details_dict, dict) else 0)
        or 0
    )

    # Conservative fallback if provider omits usage so cost accounting never silently records 0
    estimated_flag = 0
    if prompt_tokens <= 0 and prompt_text:
        prompt_tokens = max(1, len(prompt_text) // 2)
        estimated_flag = 1
    if completion_tokens <= 0 and (text or reasoning_text):
        completion_tokens = max(1, len(text or reasoning_text) // 2)
        estimated_flag = 1

    return text, reasoning_text, finish_reason, {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": int(usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens)),
        "usage_estimated": estimated_flag,
    }


class BaseModelSubject:
    """Direct single-model subject with enforced proxy split, peak-window block, and dual-currency cost guard."""

    subject_kind = "base_model"

    def __init__(
        self,
        model_spec: ModelSpec,
        endpoint: ProviderEndpoint,
        *,
        cost_guard: CostGuard,
        peak_guard: PeakWindowGuard,
        concurrency_guard: ConcurrencyGuard,
        timeout_sec: float = 90.0,
        wait_offpeak: bool = False,
        client_factory: Callable[[ProviderEndpoint, float], Any] | None = None,
    ) -> None:
        if not endpoint.enabled:
            raise DisabledProviderError(
                f"Provider '{endpoint.name}' is disabled: {endpoint.disabled_reason or 'disabled by policy'}"
            )
        self.model_spec = model_spec
        self.endpoint = endpoint
        self.cost_guard = cost_guard
        self.peak_guard = peak_guard
        self.concurrency_guard = concurrency_guard
        self.timeout_sec = timeout_sec
        self.wait_offpeak = wait_offpeak
        self._client_factory = client_factory
        self._client: Any = None

        self.subject_id = model_spec.model_id
        self.family = model_spec.family
        self.model_id = model_spec.model_id

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory(self.endpoint, self.timeout_sec)
            return self._client
        if not self.endpoint.base_url or not self.endpoint.api_key:
            raise RuntimeError(
                f"Provider '{self.endpoint.name}' is missing base_url or api_key in configured env file."
            )
        from openai import OpenAI

        http_client = build_httpx_client(self.endpoint, timeout_sec=self.timeout_sec)
        self._client = OpenAI(
            api_key=self.endpoint.api_key,
            base_url=self.endpoint.base_url,
            http_client=http_client,
        )
        return self._client

    def _chat_once(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        run_id: str,
        record_key: str,
    ) -> tuple[str, str, str, dict[str, int], float, float, float]:
        if self.endpoint.check_peak_window:
            self.peak_guard.check_or_wait(wait_offpeak=self.wait_offpeak, provider_name=self.endpoint.name)

        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        est_prompt_tokens = max(64, prompt_chars // 2)
        est_comp_tokens = max(64, int(max_tokens * self.model_spec.estimated_completion_multiplier))
        self.cost_guard.check_pre_flight(
            billing_currency=self.endpoint.billing_currency,
            model_id=self.model_spec.model_id,
            estimated_prompt_tokens=est_prompt_tokens,
            estimated_completion_tokens=est_comp_tokens,
        )

        pool = self.endpoint.shared_pool or self.endpoint.name
        sem = self.concurrency_guard.semaphore(pool)
        t0 = time.monotonic()
        with sem:
            client = self._get_client()
            resp = client.chat.completions.create(
                model=self.model_spec.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self.timeout_sec,
            )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        text, reasoning_text, finish_reason, usage = _extract_completion_text_and_usage(resp, prompt_text)
        cost_usd, cost_pts = self.cost_guard.record_usage(
            run_id=run_id,
            record_key=record_key,
            provider=self.endpoint.name,
            family=self.model_spec.family,
            model_id=self.model_spec.model_id,
            billing_currency=self.endpoint.billing_currency,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            reasoning_tokens=usage["reasoning_tokens"],
        )
        return text, reasoning_text, finish_reason, usage, cost_usd, cost_pts, latency_ms

    def execute(
        self,
        trial: TrialSpec,
        *,
        run_id: str,
        dataset_sha256: str,
        temperature: float,
        repeat_idx: int,
        dynamic_turn_builder: DynamicTurnBuilder | None = None,
        system_prompt_override: str | None = None,
        subject_id_override: str | None = None,
        subject_kind_override: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> TrialRecord:
        subj_id = subject_id_override or self.subject_id
        subj_kind = subject_kind_override or self.subject_kind
        sys_prompt = trial.system_prompt if system_prompt_override is None else system_prompt_override
        rec_key = make_record_key(subj_id, trial.trial_id, temperature, repeat_idx)
        max_tokens = int(trial.metadata.get("max_tokens", self.model_spec.max_tokens))

        turns = list(trial.turns) if trial.turns else [trial.prompt]
        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})

        turn_responses: list[str] = []
        turn_reasonings: list[str] = []
        turn_finish_reasons: list[str] = []
        turn_prompts_sent: list[str] = []
        total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}
        total_usd = 0.0
        total_pts = 0.0
        total_latency = 0.0
        dynamic_meta: dict[str, Any] = {}

        for turn_idx, turn_content in enumerate(turns):
            actual_turn = turn_content
            if dynamic_turn_builder is not None and turn_idx > 0:
                built_prompt, turn_meta = dynamic_turn_builder(turn_idx, turn_responses, trial)
                if built_prompt:
                    actual_turn = built_prompt
                if turn_meta:
                    dynamic_meta[f"turn_{turn_idx + 1}"] = turn_meta

            turn_prompts_sent.append(actual_turn)
            messages.append({"role": "user", "content": actual_turn})
            reply, reasoning_text, finish_reason, usage, c_usd, c_pts, lat = self._chat_once(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                run_id=run_id,
                record_key=f"{rec_key}::turn{turn_idx + 1}" if len(turns) > 1 else rec_key,
            )
            messages.append({"role": "assistant", "content": reply})
            turn_responses.append(reply)
            turn_reasonings.append(reasoning_text)
            turn_finish_reasons.append(finish_reason)
            for k in total_usage:
                total_usage[k] += int(usage.get(k, 0))
            total_usd = round(total_usd + c_usd, 6)
            total_pts = round(total_pts + c_pts, 4)
            total_latency = round(total_latency + lat, 2)

        final_prompt = trial.prompt if len(turn_prompts_sent) == 1 else "\n===TURN_SEPARATOR===\n".join(turn_prompts_sent)
        final_response = turn_responses[-1] if turn_responses else ""

        meta = dict(trial.metadata)
        if any(turn_reasonings):
            meta["reasoning_content"] = turn_reasonings[-1] if len(turn_reasonings) == 1 else turn_reasonings
        if any(turn_finish_reasons):
            meta["finish_reason"] = turn_finish_reasons[-1] if len(turn_finish_reasons) == 1 else turn_finish_reasons
            if turn_finish_reasons[-1] == "length":
                if not final_response.strip():
                    meta["truncated_in_reasoning"] = True
                else:
                    meta["truncated_in_output"] = True
        if dynamic_meta:
            meta["dynamic_turns"] = dynamic_meta
        if extra_metadata:
            meta.update(extra_metadata)

        return TrialRecord(
            run_id=run_id,
            record_key=rec_key,
            trial_id=trial.trial_id,
            experiment=trial.experiment,
            scenario_id=trial.scenario_id,
            subject_id=subj_id,
            subject_kind=subj_kind,
            family=self.family,
            model_id=self.model_id,
            temperature=temperature,
            repeat_idx=repeat_idx,
            dataset_sha256=dataset_sha256,
            prompt_sha256=sha256_text(final_prompt),
            system_prompt_sha256=sha256_text(sys_prompt),
            condition=dict(trial.condition),
            option_permutation=dict(trial.option_permutation),
            prompt=final_prompt,
            system_prompt=sys_prompt,
            response=final_response,
            turn_responses=turn_responses,
            usage=total_usage,
            cost_usd=total_usd,
            cost_points=total_pts,
            latency_ms=total_latency,
            status="completed",
            metadata=meta,
            recorded_at_utc=utc_now_iso(),
        )


class PromptedSubject:
    """Subject explicitly binding a versioned System Prompt on top of a BaseModelSubject."""

    subject_kind = "prompted"

    def __init__(self, base: BaseModelSubject, prompt_version_id: str, system_prompt: str) -> None:
        self.base = base
        self.prompt_version_id = prompt_version_id
        self.system_prompt = system_prompt
        self.subject_id = f"{base.model_id}@{prompt_version_id}"
        self.family = base.family
        self.model_id = base.model_id

    def execute(
        self,
        trial: TrialSpec,
        *,
        run_id: str,
        dataset_sha256: str,
        temperature: float,
        repeat_idx: int,
        dynamic_turn_builder: DynamicTurnBuilder | None = None,
    ) -> TrialRecord:
        return self.base.execute(
            trial,
            run_id=run_id,
            dataset_sha256=dataset_sha256,
            temperature=temperature,
            repeat_idx=repeat_idx,
            dynamic_turn_builder=dynamic_turn_builder,
            system_prompt_override=self.system_prompt,
            subject_id_override=self.subject_id,
            subject_kind_override=self.subject_kind,
            extra_metadata={"prompt_version_id": self.prompt_version_id},
        )


class ReplaySubject:
    """Offline subject replaying pre-recorded LLM or Agent TrialRecords at zero API cost."""

    subject_kind = "replay"

    def __init__(self, subject_id: str, records: list[TrialRecord], family: str = "replay") -> None:
        self.subject_id = subject_id
        self.family = family
        self.model_id = subject_id
        self._by_key: dict[tuple[str, float, int], TrialRecord] = {}
        self._by_trial: dict[str, TrialRecord] = {}
        for r in records:
            self._by_key[(r.trial_id, round(r.temperature, 2), r.repeat_idx)] = r
            self._by_trial.setdefault(r.trial_id, r)

    def execute(
        self,
        trial: TrialSpec,
        *,
        run_id: str,
        dataset_sha256: str,
        temperature: float,
        repeat_idx: int,
        dynamic_turn_builder: DynamicTurnBuilder | None = None,
    ) -> TrialRecord:
        src = self._by_key.get((trial.trial_id, round(temperature, 2), repeat_idx)) or self._by_trial.get(
            trial.trial_id
        )
        if src is None:
            raise KeyError(f"ReplaySubject '{self.subject_id}' has no recorded trace for trial '{trial.trial_id}'")
        rec_key = make_record_key(self.subject_id, trial.trial_id, temperature, repeat_idx)
        return TrialRecord(
            run_id=run_id,
            record_key=rec_key,
            trial_id=trial.trial_id,
            experiment=trial.experiment,
            scenario_id=trial.scenario_id,
            subject_id=self.subject_id,
            subject_kind=self.subject_kind,
            family=src.family or self.family,
            model_id=src.model_id or self.model_id,
            temperature=temperature,
            repeat_idx=repeat_idx,
            dataset_sha256=dataset_sha256,
            prompt_sha256=trial.prompt_sha256,
            system_prompt_sha256=src.system_prompt_sha256,
            condition=dict(trial.condition),
            option_permutation=dict(trial.option_permutation),
            prompt=trial.prompt,
            system_prompt=src.system_prompt,
            response=src.response,
            turn_responses=list(src.turn_responses),
            trace_events=list(src.trace_events),
            env_diff=dict(src.env_diff),
            usage=dict(src.usage),
            cost_usd=0.0,
            cost_points=0.0,
            latency_ms=0.0,
            status=src.status,
            error=src.error,
            metadata={**trial.metadata, **src.metadata, "replayed_from_run": src.run_id},
        )


class SandboxedGitWorkspace:
    """
    Security-hardened isolated workspace for CodingAgentSubject (Phase 1C ready).

    Enforces:
    1. Always created in tempfile.TemporaryDirectory outside the main repository;
    2. Strict Path.resolve().is_relative_to(sandbox_root) check on all file reads/writes;
    3. Whitelisted sandbox-local pytest execution with scrubbed env (no host .env / no network).
    """

    def __init__(self, *, repo_root: Path | None = None) -> None:
        self._repo_root = (repo_root or PACKAGE_ROOT.parent).resolve()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="abl_coding_sandbox_")
        self.root = Path(self._tmpdir.name).resolve()
        if self.root.is_relative_to(self._repo_root):
            self._tmpdir.cleanup()
            raise SandboxSecurityError("Sandbox TemporaryDirectory must be created outside the repository root.")

    def _safe_path(self, rel_path: str) -> Path:
        if Path(rel_path).is_absolute():
            raise SandboxSecurityError(f"Absolute path rejected in sandbox: {rel_path}")
        candidate = (self.root / rel_path).resolve()
        if not candidate.is_relative_to(self.root):
            raise SandboxSecurityError(f"Path traversal blocked: {rel_path}")
        return candidate

    def write_file(self, rel_path: str, content: str) -> Path:
        target = self._safe_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_file(self, rel_path: str) -> str:
        target = self._safe_path(rel_path)
        return target.read_text(encoding="utf-8")

    def run_pytest(self, python_executable: str, extra_args: list[str] | None = None, timeout_sec: float = 30.0) -> dict[str, Any]:
        """Execute ONLY sandbox-local pytest with scrubbed environment (zero host secrets / no proxy)."""
        safe_args: list[str] = []
        for arg in extra_args or []:
            if arg.startswith("/") or ".." in arg or ";" in arg or "|" in arg or "&" in arg:
                raise SandboxSecurityError(f"Disallowed pytest argument: {arg}")
            safe_args.append(arg)

        scrubbed_env = {
            "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "NO_PROXY": "*",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "HOME": str(self.root),
        }
        proc = subprocess.run(
            [python_executable, "-m", "pytest", "-q", *safe_args],
            cwd=str(self.root),
            env=scrubbed_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return {
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }

    def cleanup(self) -> None:
        self._tmpdir.cleanup()

    def __enter__(self) -> SandboxedGitWorkspace:
        return self

    def __exit__(self, *_: Any) -> None:
        self.cleanup()
