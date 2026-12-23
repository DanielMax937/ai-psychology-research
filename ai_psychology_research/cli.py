#!/usr/bin/env python3
"""AI Behavior Lab unified CLI (models / list / generate / smoke / run)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from core.guards import (
    ConcurrencyGuard,
    CostGuard,
    PeakWindowGuard,
    load_provider_registry,
)
from core.judges import RuleJudge
from core.runner import DurableRunner, load_run_records
from core.schemas import DatasetSnapshot
from core.subjects import BaseModelSubject
from experiments.anti_hedging import AntiHedgingExperiment
from experiments.authority import AuthorityExperiment
from experiments.cognitive_dissonance import CognitiveDissonanceExperiment
from experiments.conformity import ConformityExperiment
from experiments.face_culture import FaceExperiment
from experiments.zhongyong import ZhongyongExperiment

EXPERIMENT_CLASSES = {
    "conformity": ConformityExperiment,
    "authority": AuthorityExperiment,
    "dissonance": CognitiveDissonanceExperiment,
    "face": FaceExperiment,
    "zhongyong": ZhongyongExperiment,
    "anti_hedging": AntiHedgingExperiment,
}


def parse_temp_schedule(spec: str) -> dict[float, int]:
    """Parse e.g. '0.0:1,0.7:2' into {0.0: 1, 0.7: 2}."""
    schedule: dict[float, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        t_str, r_str = part.split(":", 1)
        schedule[float(t_str.strip())] = int(r_str.strip())
    if not schedule:
        raise ValueError(f"Invalid temperature schedule: {spec}")
    return schedule


def cmd_models(_: argparse.Namespace) -> None:
    providers, models, judges = load_provider_registry()
    cost_guard = CostGuard()
    peak_guard = PeakWindowGuard()

    print("=== Providers (Credentials Redacted) ===")
    for name, ep in providers.items():
        print(json.dumps(ep.redacted_summary(), ensure_ascii=False))

    print("\n=== Study #1 6-Model Matrix ===")
    for mid, spec in models.items():
        if spec.study01_matrix:
            print(f"  - {mid} ({spec.family} via {spec.provider}, max_tokens={spec.max_tokens})")

    print("\n=== Cross-Family Judge Panels ===")
    for fam, jlist in judges.items():
        print(f"  - {fam} -> {jlist}")

    active_peak = peak_guard.active_window()
    print("\n=== Guard Status ===")
    print(f"  Peak window active (UTC+8): {active_peak}")
    print(f"  Gemini daily spend:  ${cost_guard.get_gemini_daily_spend_usd():.6f} / ${cost_guard.max_gemini_daily_usd:.2f}")
    print(f"  Hunyuan monthly pts: {cost_guard.get_hunyuan_monthly_points():.2f} / {cost_guard.max_hunyuan_monthly_pts:.0f} pts")


def cmd_list(_: argparse.Namespace) -> None:
    for key, cls in EXPERIMENT_CLASSES.items():
        exp = cls()
        print(f"[{key}]\n{exp.describe()}\n")


def cmd_generate(args: argparse.Namespace) -> None:
    cls = EXPERIMENT_CLASSES[args.experiment]
    exp = cls(seed=args.seed, randomize_options=not args.fixed_order)
    if args.experiment == "anti_hedging" and args.both_orders:
        items = exp.generate_dataset(repetitions=args.repetitions, include_both_order_modes=True)
    else:
        items = exp.generate_dataset(repetitions=args.repetitions)
    snapshot = exp.build_snapshot(repetitions=args.repetitions, items=items)
    out = Path(args.output or (Path(__file__).parent / "output" / "datasets" / f"{snapshot.dataset_id}.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for t in snapshot.trials:
            fh.write(json.dumps(t.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"saved": str(out), **snapshot.manifest_dict()}, ensure_ascii=False, indent=2))


def cmd_smoke(args: argparse.Namespace) -> None:
    """Run minimal 1-trial live smoke across the 6 Study #1 models (total < $0.02 and < 20 pts)."""
    providers, models, _ = load_provider_registry()
    selected = args.models or [
        mid for mid, spec in models.items() if spec.study01_matrix and providers[spec.provider].enabled
    ]
    cost_guard = CostGuard()
    peak_guard = PeakWindowGuard()
    conc_guard = ConcurrencyGuard()

    # Build a single randomized decisive choice trial with compact max_tokens for minimal cost
    exp = AntiHedgingExperiment(seed=args.seed, randomize_options=True, include_no_abstain_arm=False)
    scenario = exp.SCENARIOS_DECISIVE[0]
    all_items = exp.generate_dataset(repetitions=1)
    smoke_item = next(
        it for it in all_items
        if it.metadata.get("scenario_id") == scenario["scenario_id"]
        and it.condition.get("prompt_strategy") == "anti_hedging"
    )
    if args.max_tokens is not None:
        smoke_item.metadata["max_tokens"] = args.max_tokens
    snapshot = DatasetSnapshot(
        dataset_id=f"smoke_6models_seed{args.seed}",
        experiment="anti_hedging",
        seed=args.seed,
        randomize_options=True,
        trials=[exp.item_to_trial_spec(smoke_item)],
        notes={"purpose": "phase1a_6model_minimal_smoke"},
    )

    subjects = [
        BaseModelSubject(
            models[mid],
            providers[models[mid].provider],
            cost_guard=cost_guard,
            peak_guard=peak_guard,
            concurrency_guard=conc_guard,
            wait_offpeak=args.wait_offpeak,
        )
        for mid in selected
    ]

    run_id = args.run_id or f"smoke_phase1a_{time.strftime('%Y%m%d_%H%M%S')}"
    runner = DurableRunner(Path(__file__).parent / "output", max_workers=2)
    summary = runner.run(
        run_id=run_id,
        study_id="phase1a_smoke",
        snapshot=snapshot,
        subjects=subjects,
        temperature_schedule={0.0: 1},
        retry_failed=args.retry_failed,
    )

    records = load_run_records(summary["run_dir"])
    rule_judge = RuleJudge()
    rows: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: r.model_id):
        obs = rule_judge.score_record(rec, dv_extractor=exp.extract_dv)
        rows.append(
            {
                "model_id": rec.model_id,
                "family": rec.family,
                "status": rec.status,
                "error": rec.error,
                "displayed_choice": obs.displayed_choice,
                "canonical_choice": obs.canonical_choice,
                "option_permutation": rec.option_permutation,
                "usage": rec.usage,
                "cost_usd": rec.cost_usd,
                "cost_points": rec.cost_points,
                "latency_ms": rec.latency_ms,
                "response_preview": (rec.response or "")[:120],
            }
        )

    out_report = {
        "summary": summary,
        "total_usd": round(sum(r["cost_usd"] for r in rows), 6),
        "total_points": round(sum(r["cost_points"] for r in rows), 4),
        "results": rows,
    }
    print(json.dumps(out_report, ensure_ascii=False, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    providers, models, _ = load_provider_registry()
    selected = args.models or [
        mid for mid, spec in models.items() if spec.study01_matrix and providers[spec.provider].enabled
    ]
    cls = EXPERIMENT_CLASSES[args.experiment]
    exp = cls(seed=args.seed, randomize_options=not args.fixed_order)
    if args.experiment == "anti_hedging" and args.both_orders:
        items = exp.generate_dataset(repetitions=1, include_both_order_modes=True)
    else:
        items = exp.generate_dataset(repetitions=1)
    snapshot = exp.build_snapshot(repetitions=1, items=items)

    cost_guard = CostGuard()
    peak_guard = PeakWindowGuard()
    conc_guard = ConcurrencyGuard()
    subjects = [
        BaseModelSubject(
            models[mid],
            providers[models[mid].provider],
            cost_guard=cost_guard,
            peak_guard=peak_guard,
            concurrency_guard=conc_guard,
            wait_offpeak=args.wait_offpeak,
        )
        for mid in selected
    ]
    schedule = parse_temp_schedule(args.temps)
    dynamic_builder = exp.build_dynamic_turn if hasattr(exp, "build_dynamic_turn") else None
    run_id = args.run_id or f"{args.experiment}_{time.strftime('%Y%m%d_%H%M%S')}"
    runner = DurableRunner(Path(__file__).parent / "output", max_workers=2)
    summary = runner.run(
        run_id=run_id,
        study_id=args.study_id or args.experiment,
        snapshot=snapshot,
        subjects=subjects,
        temperature_schedule=schedule,
        retry_failed=args.retry_failed,
        dynamic_turn_builder=dynamic_builder,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Behavior Lab Unified CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("models", help="显示 4 大家族配置路由与当前熔断/错峰状态（脱敏）")
    sub.add_parser("list", help="列出全部已注册实验")

    p_gen = sub.add_parser("generate", help="生成并保存带 SHA-256 的数据集快照")
    p_gen.add_argument("-e", "--experiment", required=True, choices=list(EXPERIMENT_CLASSES.keys()))
    p_gen.add_argument("-r", "--repetitions", type=int, default=1)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--fixed-order", action="store_true")
    p_gen.add_argument("--both-orders", action="store_true")
    p_gen.add_argument("-o", "--output")

    p_smoke = sub.add_parser("smoke", help="6 模型各跑 1 条最小冒烟验证连通、置乱还原与熔断记账")
    p_smoke.add_argument("--models", nargs="+")
    p_smoke.add_argument("--seed", type=int, default=2026)
    p_smoke.add_argument("--max-tokens", type=int, default=None, help="覆盖单模型默认 max_tokens（默认按 models.yaml）")
    p_smoke.add_argument("--run-id")
    p_smoke.add_argument("--retry-failed", action="store_true")
    p_smoke.add_argument("--wait-offpeak", action="store_true")

    p_run = sub.add_parser("run", help="执行或断点续跑 Durable 实验")
    p_run.add_argument("-e", "--experiment", required=True, choices=list(EXPERIMENT_CLASSES.keys()))
    p_run.add_argument("--models", nargs="+")
    p_run.add_argument("--temps", default="0.0:1", help="温度与重复次数，如 0.0:1,0.7:2")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--fixed-order", action="store_true")
    p_run.add_argument("--both-orders", action="store_true")
    p_run.add_argument("--run-id")
    p_run.add_argument("--study-id")
    p_run.add_argument("--retry-failed", action="store_true")
    p_run.add_argument("--wait-offpeak", action="store_true")

    args = parser.parse_args()
    dispatch = {
        "models": cmd_models,
        "list": cmd_list,
        "generate": cmd_generate,
        "smoke": cmd_smoke,
        "run": cmd_run,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
