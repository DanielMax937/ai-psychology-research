"""Durable append-only JSONL + SQLite experiment runner with idempotent resume and hard concurrency cap."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .guards import (
    BudgetExceededError,
    DisabledProviderError,
    HARD_MAX_CONCURRENCY,
    PeakWindowBlockedError,
)
from .schemas import DatasetSnapshot, RunManifest, TrialRecord, TrialSpec, utc_now_iso
from .subjects import DynamicTurnBuilder, Subject, make_record_key

FATAL_STOP_ERRORS = (BudgetExceededError, PeakWindowBlockedError, DisabledProviderError)


def _git_head_sha(cwd: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd or Path(__file__).resolve().parents[2]),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip()
    except Exception:
        return ""


class DurableRunner:
    """
    Executes trials across subjects/temperatures/repetitions with:
    - Append-only fsynced records.jsonl per completed/failed trial
    - SQLite state.sqlite index enabling O(1) idempotent resume with 0 duplicate calls
    - Hard concurrency cap (<= 2) and graceful abort on budget/peak-window blocks
    """

    def __init__(
        self,
        output_dir: Path | str,
        *,
        max_workers: int = HARD_MAX_CONCURRENCY,
        max_retries: int = 2,
        retry_base_delay_sec: float = 1.0,
        delay_between_calls: float = 0.0,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.max_workers = max(1, min(int(max_workers), HARD_MAX_CONCURRENCY))
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay_sec = float(retry_base_delay_sec)
        self.delay_between_calls = float(delay_between_calls)
        self._io_lock = threading.Lock()

    def _init_db(self, db_path: Path) -> None:
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trial_state (
                    record_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    trial_id TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    repeat_idx INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    cost_points REAL NOT NULL DEFAULT 0.0,
                    last_error TEXT NOT NULL DEFAULT '',
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_existing_status(self, db_path: Path) -> dict[str, str]:
        with sqlite3.connect(str(db_path)) as conn:
            rows = conn.execute("SELECT record_key, status FROM trial_state").fetchall()
        return {str(k): str(v) for k, v in rows}

    def _persist_record(self, db_path: Path, records_path: Path, record: TrialRecord, attempts: int) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._io_lock:
            with records_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            with sqlite3.connect(str(db_path)) as conn:
                conn.execute(
                    """
                    INSERT INTO trial_state (
                        record_key, run_id, subject_id, trial_id, temperature, repeat_idx,
                        status, attempts, cost_usd, cost_points, last_error, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(record_key) DO UPDATE SET
                        status=excluded.status,
                        attempts=excluded.attempts,
                        cost_usd=excluded.cost_usd,
                        cost_points=excluded.cost_points,
                        last_error=excluded.last_error,
                        updated_at_utc=excluded.updated_at_utc
                    """,
                    (
                        record.record_key,
                        record.run_id,
                        record.subject_id,
                        record.trial_id,
                        record.temperature,
                        record.repeat_idx,
                        record.status,
                        attempts,
                        record.cost_usd,
                        record.cost_points,
                        record.error,
                        record.recorded_at_utc,
                    ),
                )
                conn.commit()

    def run(
        self,
        *,
        run_id: str,
        study_id: str,
        snapshot: DatasetSnapshot,
        subjects: list[Subject],
        temperature_schedule: dict[float, int] | None = None,
        retry_failed: bool = False,
        dynamic_turn_builder: DynamicTurnBuilder | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Execute (or resume) a durable run.

        temperature_schedule maps temperature -> repetitions, e.g. {0.0: 1, 0.7: 3}.
        """
        schedule = temperature_schedule or {0.0: 1}
        run_dir = self.output_dir / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        db_path = run_dir / "state.sqlite"
        records_path = run_dir / "records.jsonl"
        manifest_path = run_dir / "manifest.json"
        dataset_path = run_dir / "dataset_snapshot.jsonl"

        self._init_db(db_path)

        # Save immutable dataset snapshot on first creation
        if not dataset_path.exists():
            with dataset_path.open("w", encoding="utf-8") as fh:
                for t in snapshot.trials:
                    fh.write(json.dumps(t.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")

        manifest = RunManifest(
            run_id=run_id,
            study_id=study_id,
            experiment=snapshot.experiment,
            dataset_sha256=snapshot.dataset_sha256,
            seed=snapshot.seed,
            temperatures=[float(t) for t in schedule.keys()],
            repetitions={f"{float(t):.2f}": int(r) for t, r in schedule.items()},
            subjects=[
                {
                    "subject_id": s.subject_id,
                    "subject_kind": s.subject_kind,
                    "family": s.family,
                    "model_id": s.model_id,
                }
                for s in subjects
            ],
            git_commit=_git_head_sha(),
            status="running",
            metadata={**(metadata or {}), "dataset_manifest": snapshot.manifest_dict()},
        )
        manifest_path.write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        existing = self._load_existing_status(db_path)
        work_items: list[tuple[Subject, TrialSpec, float, int, str]] = []
        skipped = 0
        for subject in subjects:
            for temp, reps in schedule.items():
                for rep_idx in range(int(reps)):
                    for trial in snapshot.trials:
                        rec_key = make_record_key(subject.subject_id, trial.trial_id, float(temp), rep_idx)
                        prev = existing.get(rec_key)
                        if prev == "completed":
                            skipped += 1
                            continue
                        if prev == "failed" and not retry_failed:
                            skipped += 1
                            continue
                        work_items.append((subject, trial, float(temp), rep_idx, rec_key))

        stop_event = threading.Event()
        fatal_error: list[Exception] = []
        completed_now = 0
        failed_now = 0
        cost_usd_now = 0.0
        cost_pts_now = 0.0

        def _execute_one(item: tuple[Subject, TrialSpec, float, int, str]) -> TrialRecord | None:
            subject, trial, temp, rep_idx, rec_key = item
            if stop_event.is_set():
                return None

            last_exc: Exception | None = None
            for attempt in range(1, self.max_retries + 2):
                if stop_event.is_set():
                    return None
                try:
                    rec = subject.execute(
                        trial,
                        run_id=run_id,
                        dataset_sha256=snapshot.dataset_sha256,
                        temperature=temp,
                        repeat_idx=rep_idx,
                        dynamic_turn_builder=dynamic_turn_builder,
                    )
                    self._persist_record(db_path, records_path, rec, attempts=attempt)
                    if self.delay_between_calls > 0:
                        time.sleep(self.delay_between_calls)
                    return rec
                except FATAL_STOP_ERRORS as exc:
                    stop_event.set()
                    fatal_error.append(exc)
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt <= self.max_retries:
                        time.sleep(self.retry_base_delay_sec * (2 ** (attempt - 1)))

            failed_rec = TrialRecord(
                run_id=run_id,
                record_key=rec_key,
                trial_id=trial.trial_id,
                experiment=trial.experiment,
                scenario_id=trial.scenario_id,
                subject_id=subject.subject_id,
                subject_kind=subject.subject_kind,
                family=subject.family,
                model_id=subject.model_id,
                temperature=temp,
                repeat_idx=rep_idx,
                dataset_sha256=snapshot.dataset_sha256,
                prompt_sha256=trial.prompt_sha256,
                system_prompt_sha256=trial.system_prompt_sha256,
                condition=dict(trial.condition),
                option_permutation=dict(trial.option_permutation),
                prompt=trial.prompt,
                system_prompt=trial.system_prompt,
                response="",
                status="failed",
                error=f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown error",
                metadata=dict(trial.metadata),
                recorded_at_utc=utc_now_iso(),
            )
            self._persist_record(db_path, records_path, failed_rec, attempts=self.max_retries + 1)
            return failed_rec

        if self.max_workers == 1 or len(work_items) <= 1:
            for item in work_items:
                if stop_event.is_set():
                    break
                rec = _execute_one(item)
                if rec is None:
                    continue
                if rec.status == "completed":
                    completed_now += 1
                    cost_usd_now = round(cost_usd_now + rec.cost_usd, 6)
                    cost_pts_now = round(cost_pts_now + rec.cost_points, 4)
                else:
                    failed_now += 1
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = [pool.submit(_execute_one, item) for item in work_items]
                for fut in as_completed(futures):
                    try:
                        rec = fut.result()
                    except FATAL_STOP_ERRORS:
                        continue
                    if rec is None:
                        continue
                    if rec.status == "completed":
                        completed_now += 1
                        cost_usd_now = round(cost_usd_now + rec.cost_usd, 6)
                        cost_pts_now = round(cost_pts_now + rec.cost_points, 4)
                    else:
                        failed_now += 1

        manifest.status = "aborted_by_guard" if fatal_error else ("completed_with_errors" if failed_now else "completed")
        manifest_path.write_text(
            json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        if fatal_error:
            raise fatal_error[0]

        return {
            "run_id": run_id,
            "run_dir": str(run_dir),
            "records_path": str(records_path),
            "db_path": str(db_path),
            "skipped_existing": skipped,
            "executed_completed": completed_now,
            "executed_failed": failed_now,
            "cost_usd": cost_usd_now,
            "cost_points": cost_pts_now,
            "status": manifest.status,
        }


def load_run_records(run_dir: Path | str, *, completed_only: bool = False) -> list[TrialRecord]:
    """Read append-only records.jsonl deduplicating by record_key (latest attempt wins)."""
    path = Path(run_dir) / "records.jsonl"
    if not path.exists():
        return []
    latest: dict[str, TrialRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = TrialRecord.from_dict(json.loads(line))
        latest[rec.record_key] = rec
    records = list(latest.values())
    if completed_only:
        records = [r for r in records if r.status == "completed"]
    return records
