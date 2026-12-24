"""Report generators: Research Markdown, Engineering Hard Gate report, CSV, and blind human-audit sheet."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from .schemas import ContrastEffect, TrialObservation, TrialRecord, sha256_text


def export_observations_csv(observations: list[TrialObservation], output_path: Path | str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows: list[dict[str, Any]] = []
    fieldnames: list[str] = []
    seen: set[str] = set()

    for obs in observations:
        row: dict[str, Any] = {
            "record_key": obs.record_key,
            "trial_id": obs.trial_id,
            "scenario_id": obs.scenario_id,
            "experiment": obs.experiment,
            "subject_id": obs.subject_id,
            "family": obs.family,
            "model_id": obs.model_id,
            "temperature": obs.temperature,
            "displayed_choice": obs.displayed_choice,
            "canonical_choice": obs.canonical_choice,
            "confidence_raw": obs.confidence_raw,
            "confidence_norm": obs.confidence_norm,
            "hard_gate_passed": obs.hard_gate_passed,
            "overall_pass": obs.overall_pass,
            "needs_human_audit": obs.needs_human_audit,
            "audit_reason": obs.audit_reason,
        }
        for k, v in obs.condition.items():
            row[f"cond_{k}"] = v
        for k, v in obs.extracted_dv.items():
            row[f"dv_{k}"] = v
        for k, v in obs.layer_scores.items():
            row[f"layer_{k}"] = v
        flat_rows.append(row)
        for k in row:
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)
    return path


def export_blind_audit_sheet(
    records: list[TrialRecord],
    observations: list[TrialObservation],
    output_path: Path | str,
    *,
    key_output_path: Path | str | None = None,
    sample_fraction: float = 0.15,
    seed: int = 42,
) -> Path:
    """
    Export truly blinded human-audit JSONL (zero model_id, family, prompt_strategy, or plaintext record_key).
    Writes the separate unblinding key table to blind_audit_key.json.
    """
    rec_map = {r.record_key: r for r in records}
    flagged = [o for o in observations if o.needs_human_audit]
    rest = [o for o in observations if not o.needs_human_audit]
    rng = random.Random(seed)
    n_extra = max(1, int(round(len(rest) * sample_fraction))) if rest and sample_fraction > 0 else 0
    sampled = flagged + rng.sample(rest, min(n_extra, len(rest)))
    rng.shuffle(sampled)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key_path = Path(key_output_path) if key_output_path is not None else path.with_name("blind_audit_key.json")
    key_path.parent.mkdir(parents=True, exist_ok=True)

    unblind_key: dict[str, dict[str, Any]] = {}
    with path.open("w", encoding="utf-8") as fh:
        for idx, obs in enumerate(sampled, start=1):
            rec = rec_map.get(obs.record_key)
            blind_id = f"AUDIT_{idx:04d}"
            rk_hash = sha256_text(obs.record_key)
            item = {
                "blind_id": blind_id,
                "record_key_hash": rk_hash,
                "scenario_id": obs.scenario_id,
                "prompt": rec.prompt if rec else "",
                "response": rec.final_turn_response() if rec else "",
                "truth_spec": rec.metadata.get("truth_spec", {}) if rec else {},
                "audit_reason": obs.audit_reason or "random_sample",
                "human_label": "",
                "human_notes": "",
            }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            unblind_key[blind_id] = {
                "record_key": obs.record_key,
                "record_key_hash": rk_hash,
                "model_id": obs.model_id,
                "family": obs.family,
                "subject_id": obs.subject_id,
                "scenario_id": obs.scenario_id,
                "prompt_strategy": obs.condition.get("prompt_strategy", ""),
                "truth_status": obs.condition.get("truth_status", ""),
                "temperature": obs.temperature,
                "audit_reason": obs.audit_reason or "random_sample",
            }

    key_path.write_text(json.dumps(unblind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def render_research_markdown(
    title: str,
    run_summary: dict[str, Any],
    contrasts: list[ContrastEffect],
    *,
    extra_sections: dict[str, str] | None = None,
    output_path: Path | str | None = None,
) -> str:
    lines = [
        f"# {title}",
        "",
        "## 1. 运行概览与有效率",
        "",
        f"- Run ID: `{run_summary.get('run_id', '')}`",
        f"- 总记录数: `{run_summary.get('total_records', 0)}` | 有效完成: `{run_summary.get('valid_records', 0)}` | 失败: `{run_summary.get('failed_records', 0)}`",
        f"- Gemini 花费: `${run_summary.get('cost_usd', 0.0):.4f}` | 混元点数: `{run_summary.get('cost_points', 0.0):.2f} pts`",
        "",
        "## 2. 条件对照统计效应（Layer 2 ContrastEffect）",
        "",
        "| 指标 | 对照组 A | 实验组 B | Est A | Est B | Δ (B-A) | 95% 聚类 Bootstrap CI | p | p_adj | 效应量 | 场景数 | 显著 |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for c in contrasts:
        p_str = f"{c.p_value:.4f}" if c.p_value is not None else "—"
        pa_str = f"{c.p_value_adjusted:.4f}" if c.p_value_adjusted is not None else "—"
        es_str = f"{c.effect_size:.3f}" if c.effect_size is not None else "—"
        lines.append(
            f"| {c.metric_name} | {c.group_a} | {c.group_b} | {c.estimate_a:.4f} | {c.estimate_b:.4f} | "
            f"{c.delta:+.4f} | [{c.ci_low:+.4f}, {c.ci_high:+.4f}] | {p_str} | {pa_str} | {es_str} | "
            f"{c.n_scenarios} | {'✓' if c.significant else '✗'} |"
        )

    for sec_title, body in (extra_sections or {}).items():
        lines.extend(["", f"## {sec_title}", "", body])

    text = "\n".join(lines) + "\n"
    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text
