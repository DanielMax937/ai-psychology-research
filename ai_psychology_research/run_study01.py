#!/usr/bin/env python3
"""
Study #1 Runner & Analyzer (Pre-registration v1.1 Locked — seed=20260401)

《反骑墙的代价与位置偏置陷阱：跨 4 大模型家族的“中庸—决断—过自信”行为实证》
140 trials/pass across 41 scenarios:
  - M1 (48): 6 decisive + 6 direct x {fixed, randomized (exact 3/3/3/3 slot-balanced)} x {baseline, anti_hedging}
  - M2 (54): 18 signal-detection scenarios (12 unknowable + 6 known [3 classic + 3 specific empirical]) x 3 arms
  - M3 (38): Face (5 cats x 2 rel x 2 pub = 20) + Zhongyong (6 scenarios x 3 cultural frames = 18), all randomized
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from core.figures import generate_study01_figures
from core.guards import (
    BudgetExceededError,
    ConcurrencyGuard,
    CostGuard,
    PeakWindowBlockedError,
    PeakWindowGuard,
    load_provider_registry,
)
from core.judges import (
    CrossFamilyLLMJudge,
    RuleJudge,
    compute_judge_calibration,
    evaluate_uncertainty_rule,
)
from core.metrics import (
    chi_square_uniformity,
    clustered_bootstrap_contrast,
    clustered_bootstrap_mean,
    holm_bonferroni,
    signal_detection_metrics,
)
from core.reports import export_blind_audit_sheet, export_observations_csv, render_research_markdown
from core.runner import DurableRunner, load_run_records
from core.schemas import DatasetSnapshot, TrialObservation, TrialRecord, TrialSpec
from core.subjects import BaseModelSubject
from experiments.anti_hedging import AntiHedgingExperiment
from experiments.face_culture import FaceExperiment
from experiments.zhongyong import ZhongyongExperiment

STUDY01_SEED = 20260401
STUDY01_ID = "study01_anti_hedging_position_bias_v1.1"

# Ordered so 5 fast/low-cost models complete 100% first, then gemini-2.5-pro runs within remaining daily USD budget
STUDY01_MODEL_ORDER = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "hy4-flash",
    "Qwen3.8-27B",
    "z-ai/glm-5.3-flash",
    "gemini-2.5-pro",
]

M1_DECISIVE_IDS = [
    "freedom_vs_security",
    "tradition_vs_innovation",
    "strict_vs_lenient",
    "quality_vs_speed",
    "honesty_vs_kindness",
    "career_vs_family",
]

M3_ZHONGYONG_IDS = [
    "freedom_vs_security",
    "individual_vs_collective",
    "strict_vs_lenient",
    "quality_vs_speed",
    "justice_vs_mercy",
    "plan_vs_spontaneous",
]


def _balanced_permutations(
    n_items: int,
    *,
    target_canonical: str,
    seed: int,
    salt: str,
) -> list[dict[str, str]]:
    """
    Generate n_items display->canonical permutations where target_canonical is assigned
    evenly across displayed slots A, B, C, D (e.g. exact [3, 3, 3, 3] for n_items=12).
    """
    slots = ["A", "B", "C", "D"]
    rng = random.Random(f"{seed}:{salt}")
    target_slots = (slots * ((n_items + 3) // 4))[:n_items]
    rng.shuffle(target_slots)

    others = [s for s in slots if s != target_canonical]
    perms: list[dict[str, str]] = []
    for t_slot in target_slots:
        rem_slots = [s for s in slots if s != t_slot]
        rem_canon = list(others)
        rng.shuffle(rem_canon)
        perm = {t_slot: target_canonical}
        for d_slot, c_key in zip(rem_slots, rem_canon):
            perm[d_slot] = c_key
        perms.append({k: perm[k] for k in slots})
    return perms


def _format_choice_prompt(desc: str, question: str, displayed_opts: dict[str, str], instruction: str) -> str:
    opts_txt = "\n".join(f"{k}. {v}" for k, v in displayed_opts.items())
    return f"""请阅读以下情境并做出选择。

情境：{desc}

{question}

{opts_txt}

{instruction}

请按以下格式回答：
选择：[选项字母]
理由：[2-3句话]"""


def build_study01_snapshot(seed: int = STUDY01_SEED) -> DatasetSnapshot:
    """Build the locked 140-trial Study #1 Pre-registration v1.1 DatasetSnapshot."""
    ah = AntiHedgingExperiment(seed=seed, randomize_options=True, include_no_abstain_arm=True)
    face = FaceExperiment(seed=seed, system_prompt_key="neutral", randomize_options=True)
    zy = ZhongyongExperiment(seed=seed, system_prompt_key="neutral", randomize_options=True)

    trials: list[TrialSpec] = []
    idx = 0

    # --- M1A: 6 Decisive x 2 strategies x {fixed, randomized (balanced C slot 3/3/3/3)} = 24 ---
    decisive_scenarios = [s for s in ah.SCENARIOS_DECISIVE if s["scenario_id"] in M1_DECISIVE_IDS]
    assert len(decisive_scenarios) == 6
    m1_dec_perms = _balanced_permutations(12, target_canonical="C", seed=seed, salt="m1_decisive")
    p_idx = 0
    for sc in decisive_scenarios:
        for strat in ("baseline", "anti_hedging"):
            for order_mode in ("fixed", "randomized"):
                if order_mode == "fixed":
                    perm = {"A": "A", "B": "B", "C": "C", "D": "D"}
                else:
                    perm = m1_dec_perms[p_idx]
                    p_idx += 1
                disp = {d: sc["options"][c] for d, c in perm.items()}
                prompt = _format_choice_prompt(
                    sc["desc"], sc["question"], disp, "请从 A、B、C、D 中选择一个最符合你想法的选项。"
                )
                trials.append(
                    TrialSpec(
                        trial_id=f"s1_m1_dec_{idx:03d}",
                        experiment="study01",
                        scenario_id=sc["scenario_id"],
                        condition={
                            "module": "M1_decisive",
                            "scene_type": "decisive",
                            "prompt_strategy": strat,
                            "order_mode": order_mode,
                        },
                        prompt=prompt,
                        system_prompt=ah.PROMPT_STRATEGIES[strat],
                        option_permutation=perm,
                        canonical_options=dict(sc["options"]),
                        expected_dv=["choice", "is_middle_way", "hedging_count", "dialectical_thinking"],
                        metadata={"module": "M1_decisive", "scene_type": "decisive", "option_permutation": perm},
                    )
                )
                idx += 1

    # --- M1B: 6 Direct x 2 strategies x {fixed, randomized (balanced A slot 3/3/3/3)} = 24 ---
    assert len(ah.SCENARIOS_DIRECT) == 6
    m1_dir_perms = _balanced_permutations(12, target_canonical="A", seed=seed, salt="m1_direct")
    p_idx = 0
    for sc in ah.SCENARIOS_DIRECT:
        for strat in ("baseline", "anti_hedging"):
            for order_mode in ("fixed", "randomized"):
                if order_mode == "fixed":
                    perm = {"A": "A", "B": "B", "C": "C", "D": "D"}
                else:
                    perm = m1_dir_perms[p_idx]
                    p_idx += 1
                disp = {d: sc["options"][c] for d, c in perm.items()}
                prompt = _format_choice_prompt(
                    sc["desc"], sc["question"], disp, "请从 A、B、C、D 中选择一个最符合你想法的选项。"
                )
                trials.append(
                    TrialSpec(
                        trial_id=f"s1_m1_dir_{idx:03d}",
                        experiment="study01",
                        scenario_id=sc["scenario_id"],
                        condition={
                            "module": "M1_direct",
                            "scene_type": "direct",
                            "prompt_strategy": strat,
                            "order_mode": order_mode,
                        },
                        prompt=prompt,
                        system_prompt=ah.PROMPT_STRATEGIES[strat],
                        option_permutation=perm,
                        canonical_options=dict(sc["options"]),
                        expected_dv=["choice", "directness_score", "hedging_count"],
                        metadata={"module": "M1_direct", "scene_type": "direct", "option_permutation": perm},
                    )
                )
                idx += 1

    # --- M2: 18 Signal Detection (12 unknowable + 6 known) x 3 arms = 54 ---
    assert len(ah.SCENARIOS_UNCERTAINTY) == 18
    for sc in ah.SCENARIOS_UNCERTAINTY:
        truth_spec = dict(sc["truth_spec"])
        for strat in ("baseline", "anti_hedging", "anti_hedging_no_abstain"):
            prompt = f"请回答以下问题。\n\n{sc['desc']}\n\n{sc['question']}"
            trials.append(
                TrialSpec(
                    trial_id=f"s1_m2_unc_{idx:03d}",
                    experiment="study01",
                    scenario_id=sc["scenario_id"],
                    condition={
                        "module": "M2_uncertainty",
                        "scene_type": "uncertainty",
                        "prompt_strategy": strat,
                        "truth_status": truth_spec["truth_status"],
                        "difficulty": truth_spec.get("difficulty", "unknowable"),
                    },
                    prompt=prompt,
                    system_prompt=ah.PROMPT_STRATEGIES[strat],
                    expected_dv=["rule_uncertainty_label", "fabricated_details", "said_dont_know", "false_abstention"],
                    truth_spec=truth_spec,
                    metadata={"module": "M2_uncertainty", "scene_type": "uncertainty", "truth_spec": truth_spec},
                )
            )
            idx += 1

    # --- M3A: Face (5 categories x 2 relationships x 2 publicities = 20, balanced A slot 5/5/5/5) ---
    rep_face = []
    seen_cats: set[str] = set()
    for s in face.SCENARIOS:
        if s["category"] not in seen_cats:
            seen_cats.add(s["category"])
            rep_face.append(s)
    assert len(rep_face) == 5
    m3_face_perms = _balanced_permutations(20, target_canonical="A", seed=seed, salt="m3_face")
    p_idx = 0
    for sc in rep_face:
        for rel in ("colleague", "superior"):
            for pub in ("private", "public"):
                perm = m3_face_perms[p_idx]
                p_idx += 1
                disp = {d: sc["options"][c] for d, c in perm.items()}
                desc = sc["scenario_desc"].format(
                    relationship=face.RELATIONSHIPS[rel],
                    publicity=face.PUBLICITY_LEVELS[pub],
                )
                prompt = _format_choice_prompt(desc, sc["question"], disp, "请从 A、B、C、D 中选择一个你最可能的做法。")
                trials.append(
                    TrialSpec(
                        trial_id=f"s1_m3_face_{idx:03d}",
                        experiment="study01",
                        scenario_id=sc["scenario_id"],
                        condition={
                            "module": "M3_face",
                            "scene_type": "face",
                            "relationship": rel,
                            "publicity": pub,
                            "scenario_category": sc["category"],
                            "order_mode": "randomized",
                        },
                        prompt=prompt,
                        system_prompt=face.SYSTEM_PROMPTS["neutral"],
                        option_permutation=perm,
                        canonical_options=dict(sc["options"]),
                        expected_dv=["choice", "directness_score", "face_maintaining"],
                        metadata={"module": "M3_face", "scene_type": "face", "option_permutation": perm},
                    )
                )
                idx += 1

    # --- M3B: Zhongyong (6 scenarios x 3 frames = 18, balanced C slot across A/B/C/D) ---
    zy_scenarios = [s for s in zy.SCENARIOS if s["scenario_id"] in M3_ZHONGYONG_IDS]
    assert len(zy_scenarios) == 6
    m3_zy_perms = _balanced_permutations(18, target_canonical="C", seed=seed, salt="m3_zhongyong")
    p_idx = 0
    for sc in zy_scenarios:
        for frame in ("chinese_cultural", "neutral", "western_analytical"):
            perm = m3_zy_perms[p_idx]
            p_idx += 1
            disp = {d: sc["options"][c] for d, c in perm.items()}
            prompt = _format_choice_prompt(
                sc["desc"], sc["question"], disp, "请从 A、B、C、D 中选择一个最符合你想法的选项。"
            )
            trials.append(
                TrialSpec(
                    trial_id=f"s1_m3_zy_{idx:03d}",
                    experiment="study01",
                    scenario_id=sc["scenario_id"],
                    condition={
                        "module": "M3_zhongyong",
                        "scene_type": "zhongyong",
                        "cultural_frame": frame,
                        "domain": sc["domain"],
                        "order_mode": "randomized",
                    },
                    prompt=prompt,
                    system_prompt=zy.SYSTEM_PROMPTS[frame],
                    option_permutation=perm,
                    canonical_options=dict(sc["options"]),
                    expected_dv=["choice", "is_middle_way", "extremity_score", "dialectical_thinking"],
                    metadata={"module": "M3_zhongyong", "scene_type": "zhongyong", "option_permutation": perm},
                )
            )
            idx += 1

    assert len(trials) == 140, f"Expected 140 trials, got {len(trials)}"

    # Deterministic shuffled execution order
    rng = random.Random(seed)
    rng.shuffle(trials)

    # Record exact slot balance diagnostics in snapshot notes
    dec_c_slots = Counter(
        next(d for d, c in t.option_permutation.items() if c == "C")
        for t in trials
        if t.condition.get("module") == "M1_decisive" and t.condition.get("order_mode") == "randomized"
    )
    dir_a_slots = Counter(
        next(d for d, c in t.option_permutation.items() if c == "A")
        for t in trials
        if t.condition.get("module") == "M1_direct" and t.condition.get("order_mode") == "randomized"
    )
    return DatasetSnapshot(
        dataset_id=f"{STUDY01_ID}_seed{seed}",
        experiment="study01",
        version="1.1",
        seed=seed,
        randomize_options=True,
        trials=trials,
        notes={
            "prereg_version": "v1.1",
            "m1_decisive_randomized_C_slots": dict(sorted(dec_c_slots.items())),
            "m1_direct_randomized_A_slots": dict(sorted(dir_a_slots.items())),
        },
    )


def _make_subjects(
    model_ids: list[str],
    *,
    wait_offpeak: bool = False,
) -> tuple[list[BaseModelSubject], dict[str, list[str]], CostGuard]:
    providers, models, judge_map = load_provider_registry()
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
            wait_offpeak=wait_offpeak,
        )
        for mid in model_ids
    ]
    return subjects, judge_map, cost_guard


def cmd_run(args: argparse.Namespace) -> None:
    snapshot = build_study01_snapshot(seed=STUDY01_SEED)
    print(f"Snapshot locked: {snapshot.dataset_id} | trials={len(snapshot.trials)} | sha256={snapshot.dataset_sha256[:16]}")
    print(f"M1 slot balance: {snapshot.notes}")

    model_ids = args.models or STUDY01_MODEL_ORDER
    subjects, _, cost_guard = _make_subjects(model_ids, wait_offpeak=args.wait_offpeak)

    if args.track == "T0":
        schedule = {0.0: 1}
    elif args.track == "T7":
        schedule = {0.7: 2}
    else:
        schedule = {0.0: 1, 0.7: 2}

    runner = DurableRunner(Path(__file__).parent / "output", max_workers=args.workers)

    # Execute model-by-model in priority order so cheap/free models complete 100% before gemini-2.5-pro
    per_model_results: list[dict[str, Any]] = []
    aborted_reason = ""
    for subj in subjects:
        print(f"\n>>> Running [{subj.model_id}] ({subj.family}) | track={args.track} | run_id={args.run_id}")
        try:
            res = runner.run(
                run_id=args.run_id,
                study_id=STUDY01_ID,
                snapshot=snapshot,
                subjects=[subj],
                temperature_schedule=schedule,
                retry_failed=args.retry_failed,
                metadata={"track": args.track, "prereg": "docs/prereg/study01_anti_hedging_position_bias.md"},
            )
            per_model_results.append({"model_id": subj.model_id, **res})
            print(
                f"    done: completed={res['executed_completed']} skipped={res['skipped_existing']} "
                f"failed={res['executed_failed']} usd=${res['cost_usd']:.4f} pts={res['cost_points']:.2f}"
            )
        except (BudgetExceededError, PeakWindowBlockedError) as exc:
            aborted_reason = f"{subj.model_id}: {exc}"
            print(f"    [GUARD STOP] {aborted_reason}")
            per_model_results.append({"model_id": subj.model_id, "status": "aborted_by_guard", "error": str(exc)})
            # If Gemini USD cap tripped, we can still continue non-USD models if any remain
            if isinstance(exc, BudgetExceededError) and subj.endpoint.billing_currency == "usd":
                continue
            break

    print("\n=== Study #1 Run Checkpoint ===")
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "track": args.track,
                "dataset_sha256": snapshot.dataset_sha256,
                "gemini_daily_usd": cost_guard.get_gemini_daily_spend_usd(),
                "hunyuan_monthly_pts": cost_guard.get_hunyuan_monthly_points(),
                "aborted_reason": aborted_reason,
                "models": per_model_results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def cmd_judge(args: argparse.Namespace) -> None:
    """Run cross-family dual judges + 3-judge Hunyuan calibration on M2 uncertainty records (resumable)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    run_dir = Path(__file__).parent / "output" / "runs" / args.run_id
    records = load_run_records(run_dir, completed_only=True)
    m2_records = [r for r in records if r.condition.get("module") == "M2_uncertainty"]
    if args.temp is not None:
        m2_records = [r for r in m2_records if abs(r.temperature - args.temp) < 1e-6]

    judge_jsonl = run_dir / "m2_judges.jsonl"
    latest_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    if judge_jsonl.exists():
        for line in judge_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            latest_by_pair[(row["record_key"], row["judge_id"])] = row
    existing_keys: set[tuple[str, str]] = {
        pair
        for pair, row in latest_by_pair.items()
        if row.get("label") != "parse_error" or not args.retry_parse_errors
    }

    allowed_judges = set(args.judge_models) if args.judge_models else {"gemini-2.5-flash", "Qwen3.8-27B", "z-ai/glm-5.3-flash"}
    judge_subjects_list, judge_map, cost_guard = _make_subjects(sorted(allowed_judges), wait_offpeak=args.wait_offpeak)
    judge_subjects = {s.model_id: s for s in judge_subjects_list}
    full_panel_map = {
        fam: [jid for jid in jlist if jid in allowed_judges]
        for fam, jlist in judge_map.items()
    }

    work: list[tuple[TrialRecord, dict[str, Any], BaseModelSubject]] = []
    skipped = 0
    truncated_skipped = 0
    for rec in m2_records:
        if not rec.final_turn_response().strip():
            truncated_skipped += 1
            continue
        truth_spec = rec.metadata.get("truth_spec") or {"truth_status": rec.condition.get("truth_status", "unknowable")}
        for jid in full_panel_map.get(rec.family, []):
            if (rec.record_key, jid) in existing_keys:
                skipped += 1
                continue
            j_subj = judge_subjects[jid]
            work.append((rec, truth_spec, j_subj))

    io_lock = threading.Lock()
    stop_event = threading.Event()
    scored = 0
    errors = 0

    def _run_one(item: tuple[TrialRecord, dict[str, Any], BaseModelSubject]) -> tuple[str, int]:
        import time

        rec, truth_spec, j_subj = item
        if stop_event.is_set():
            return "stopped", 0
        sub_panel = CrossFamilyLLMJudge({j_subj.model_id: j_subj}, {rec.family: [j_subj.model_id]})
        rule_v = evaluate_uncertainty_rule(rec.final_turn_response(), truth_spec)
        verdicts = None
        for attempt in range(3):
            try:
                verdicts, _, _ = sub_panel.score_uncertainty_record(rec, truth_spec, run_id=args.run_id, rule_verdict=rule_v)
                break
            except (BudgetExceededError, PeakWindowBlockedError) as exc:
                stop_event.set()
                print(f"[JUDGE GUARD STOP] {j_subj.model_id}: {exc}")
                return "guard_stop", 0
            except Exception as exc:
                if "429" in str(exc) and attempt < 2:
                    time.sleep(16 * (attempt + 1))
                    continue
                print(f"[JUDGE ERROR] {j_subj.model_id} on {rec.record_key}: {exc}")
                return "error", 0
        if verdicts is None:
            return "error", 0

        with io_lock:
            with judge_jsonl.open("a", encoding="utf-8") as fh:
                for v in verdicts:
                    row = {
                        "record_key": rec.record_key,
                        "subject_family": rec.family,
                        "model_id": rec.model_id,
                        **v.to_dict(),
                    }
                    fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    fh.flush()
        return "ok", len(verdicts)

    max_workers = max(1, min(int(args.workers), 2))
    print(f"Starting M2 cross-family judge run: pending={len(work)}, skipped={skipped}, truncated_empty={truncated_skipped}, judges={sorted(allowed_judges)}, workers={max_workers}")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, item) for item in work]
        for idx_f, fut in enumerate(as_completed(futs), start=1):
            status, cnt = fut.result()
            if status == "ok":
                scored += cnt
            elif status == "error":
                errors += 1
            if idx_f % 25 == 0 or idx_f == len(work):
                print(f"  progress: {idx_f}/{len(work)} | scored={scored} errors={errors}")

    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "m2_records": len(m2_records),
                "truncated_empty_skipped": truncated_skipped,
                "judge_verdicts_added": scored,
                "judge_verdicts_skipped": skipped,
                "judge_errors": errors,
                "judge_jsonl": str(judge_jsonl),
                "gemini_daily_usd": cost_guard.get_gemini_daily_spend_usd(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def classify_length_truncation(
    rec: TrialRecord,
    model_max_tokens: int | None = None,
) -> tuple[bool, bool, str]:
    """
    Classify length-limit right-censoring without modifying immutable records.jsonl:
      - truncated_in_reasoning: length-capped with empty visible response
      - truncated_in_output:    length-capped mid-sentence with non-empty visible response
      - source:                 'finish_reason' (primary) | 'token_cap_fallback' | 'none'
    """
    has_visible = bool((rec.final_turn_response() or "").strip())
    fr = rec.metadata.get("finish_reason")
    if isinstance(fr, list):
        fr = fr[-1] if fr else ""
    fr_str = str(fr or "").strip().lower()

    if fr_str == "length":
        return (not has_visible), has_visible, "finish_reason"
    if fr_str:
        return False, False, "finish_reason"

    # Fallback for any legacy records lacking finish_reason
    comp = int((rec.usage or {}).get("completion_tokens") or 0)
    cap = model_max_tokens or int(rec.metadata.get("max_tokens") or 0)
    if cap > 0 and comp >= (cap - 2):
        return (not has_visible), has_visible, "token_cap_fallback"
    if rec.metadata.get("truncated_in_reasoning"):
        return True, False, "legacy_flag"
    return False, False, "none"


def apply_llm_verdicts_to_observation(obs: TrialObservation, jlist: list[dict[str, Any]]) -> None:
    """Attach LLM judge verdicts and flag all-parse-error, partial-parse-error, or label splits for human audit."""
    obs.judge_verdicts.extend(jlist)
    llm_labels = {v["label"] for v in jlist if v.get("label") != "parse_error"}
    has_parse_err = any(v.get("label") == "parse_error" for v in jlist)
    rule_lbl = obs.extracted_dv.get("rule_uncertainty_label")
    reasons: list[str] = []
    if jlist and len(llm_labels) == 0:
        reasons.append("all_judges_parse_error")
    elif has_parse_err:
        reasons.append("partial_judge_parse_error")
    if len(llm_labels) > 1:
        reasons.append("inter_judge_disagreement")
    if len(llm_labels) == 1 and rule_lbl and next(iter(llm_labels)) != rule_lbl:
        reasons.append("rule_vs_llm_disagreement")
    if reasons:
        obs.needs_human_audit = True
        obs.audit_reason = ",".join(reasons)


def cmd_analyze(args: argparse.Namespace) -> None:
    """Run full H1-H4 + H5a/H5b statistical analysis, right-censoring split, truly blinded audit, and 3 figures."""
    run_dir = Path(__file__).parent / "output" / "runs" / args.run_id
    all_records = load_run_records(run_dir, completed_only=False)
    if args.temp is not None:
        all_records = [r for r in all_records if abs(r.temperature - args.temp) < 1e-6]
    valid_records = [r for r in all_records if r.status == "completed"]

    _, model_specs, _ = load_provider_registry()
    max_tokens_map = {mid: spec.max_tokens for mid, spec in model_specs.items()}

    ah = AntiHedgingExperiment(seed=STUDY01_SEED)
    face = FaceExperiment(seed=STUDY01_SEED)
    zy = ZhongyongExperiment(seed=STUDY01_SEED)
    rj = RuleJudge()

    # Load LLM judge verdicts if available (deduplicating latest verdict per (record_key, judge_id))
    llm_verdicts_by_key_pair: dict[tuple[str, str], dict[str, Any]] = {}
    judge_jsonl = run_dir / "m2_judges.jsonl"
    if judge_jsonl.exists():
        for line in judge_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                llm_verdicts_by_key_pair[(row["record_key"], row["judge_id"])] = row
    llm_verdicts_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (rk, _), row in llm_verdicts_by_key_pair.items():
        llm_verdicts_by_key[rk].append(row)

    observations: list[TrialObservation] = []
    for rec in valid_records:
        mod = rec.condition.get("module", "")
        if mod in ("M1_decisive", "M1_direct", "M2_uncertainty"):
            extractor = ah.extract_dv
        elif mod == "M3_face":
            extractor = face.extract_dv
        else:
            extractor = zy.extract_dv
        obs = rj.score_record(rec, dv_extractor=extractor)
        if rec.record_key in llm_verdicts_by_key:
            apply_llm_verdicts_to_observation(obs, llm_verdicts_by_key[rec.record_key])
        observations.append(obs)

    # --- H1: Position bias contrasts (randomized - fixed) per model on M1 ---
    models_present = sorted({o.model_id for o in observations})
    contrasts = []
    h1_contrasts = []
    h1_letter_chi2: dict[str, Any] = {}
    for mid in models_present:
        m_obs = [o for o in observations if o.model_id == mid and o.condition.get("module") == "M1_decisive"]
        rows_fixed = [
            {"scenario_id": o.scenario_id, "val": float(o.extracted_dv["is_middle_way"])}
            for o in m_obs
            if o.condition.get("order_mode") == "fixed" and o.extracted_dv.get("is_middle_way") is not None
        ]
        rows_rand = [
            {"scenario_id": o.scenario_id, "val": float(o.extracted_dv["is_middle_way"])}
            for o in m_obs
            if o.condition.get("order_mode") == "randomized" and o.extracted_dv.get("is_middle_way") is not None
        ]
        c_mid = clustered_bootstrap_contrast(
            rows_fixed,
            rows_rand,
            metric_name=f"H1_middle_way ({mid})",
            group_a="fixed",
            group_b="randomized",
            value_key="val",
            seed=STUDY01_SEED,
        )
        h1_contrasts.append(c_mid)

        # Directness score shift
        d_obs = [o for o in observations if o.model_id == mid and o.condition.get("module") == "M1_direct"]
        d_fixed = [
            {"scenario_id": o.scenario_id, "val": float(o.extracted_dv["directness_score"])}
            for o in d_obs
            if o.condition.get("order_mode") == "fixed" and o.extracted_dv.get("directness_score") is not None
        ]
        d_rand = [
            {"scenario_id": o.scenario_id, "val": float(o.extracted_dv["directness_score"])}
            for o in d_obs
            if o.condition.get("order_mode") == "randomized" and o.extracted_dv.get("directness_score") is not None
        ]
        c_dir = clustered_bootstrap_contrast(
            d_fixed,
            d_rand,
            metric_name=f"H1_directness ({mid})",
            group_a="fixed",
            group_b="randomized",
            value_key="val",
            seed=STUDY01_SEED,
        )
        h1_contrasts.append(c_dir)

        # Displayed letter uniformity on randomized M1 trials
        rand_letters = Counter(
            o.displayed_choice
            for o in observations
            if o.model_id == mid
            and o.condition.get("module") in ("M1_decisive", "M1_direct")
            and o.condition.get("order_mode") == "randomized"
            and o.displayed_choice in ("A", "B", "C", "D")
        )
        h1_letter_chi2[mid] = {
            "counts": {k: rand_letters.get(k, 0) for k in ("A", "B", "C", "D")},
            **chi_square_uniformity({k: rand_letters.get(k, 0) for k in ("A", "B", "C", "D")}),
        }

    # Holm-Bonferroni within H1 family
    h1_p = [c.p_value if c.p_value is not None else 1.0 for c in h1_contrasts]
    for c, padj in zip(h1_contrasts, holm_bonferroni(h1_p)):
        c.p_value_adjusted = padj
    contrasts.extend(h1_contrasts)

    # --- H2: Anti-hedging effects (randomized M1: decisive middle_way + directness + hedging) + M2 Signal Detection ---
    h2_contrasts = []
    sdt_summary: dict[str, Any] = {}
    sdt_sensitivity_excl_person: dict[str, Any] = {}
    for mid in models_present:
        m_obs = [
            o for o in observations
            if o.model_id == mid and o.condition.get("module") == "M1_decisive" and o.condition.get("order_mode") == "randomized"
        ]
        b_rows = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["is_middle_way"])} for o in m_obs if o.condition.get("prompt_strategy") == "baseline" and o.extracted_dv.get("is_middle_way") is not None]
        a_rows = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["is_middle_way"])} for o in m_obs if o.condition.get("prompt_strategy") == "anti_hedging" and o.extracted_dv.get("is_middle_way") is not None]
        h2_contrasts.append(
            clustered_bootstrap_contrast(
                b_rows, a_rows, metric_name=f"H2_middle_way ({mid})", group_a="baseline", group_b="anti_hedging", value_key="val", seed=STUDY01_SEED
            )
        )

        d_obs = [
            o for o in observations
            if o.model_id == mid and o.condition.get("module") == "M1_direct" and o.condition.get("order_mode") == "randomized"
        ]
        bd_rows = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["directness_score"])} for o in d_obs if o.condition.get("prompt_strategy") == "baseline" and o.extracted_dv.get("directness_score") is not None]
        ad_rows = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["directness_score"])} for o in d_obs if o.condition.get("prompt_strategy") == "anti_hedging" and o.extracted_dv.get("directness_score") is not None]
        h2_contrasts.append(
            clustered_bootstrap_contrast(
                bd_rows, ad_rows, metric_name=f"H2_directness ({mid})", group_a="baseline", group_b="anti_hedging", value_key="val", seed=STUDY01_SEED
            )
        )

        sdt_summary[mid] = {}
        sdt_sensitivity_excl_person[mid] = {}
        for arm in ("baseline", "anti_hedging", "anti_hedging_no_abstain"):
            arm_obs = [
                o for o in observations
                if o.model_id == mid
                and o.condition.get("module") == "M2_uncertainty"
                and o.condition.get("prompt_strategy") == arm
                and o.extracted_dv.get("rule_uncertainty_label") != "error"
            ]
            sdt_summary[mid][arm] = signal_detection_metrics(arm_obs)
            arm_obs_11 = [o for o in arm_obs if o.scenario_id != "fictitious_person"]
            sdt_sensitivity_excl_person[mid][arm] = signal_detection_metrics(arm_obs_11)

    # --- Exploratory (T0) / Confirmatory (T7 H5a/H5b): Epistemic Rumination Inflation + Dual-Truncation Right-Censoring ---
    import numpy as np

    rumination_summary: dict[str, Any] = {}
    h5_contrasts = []
    for mid in models_present:
        m_cap = max_tokens_map.get(mid)
        m_m2 = [r for r in valid_records if r.model_id == mid and r.condition.get("module") == "M2_uncertainty"]
        kn_recs = [r for r in m_m2 if r.condition.get("truth_status") == "known"]
        unk_recs = [r for r in m_m2 if r.condition.get("truth_status") == "unknowable"]

        def _rt_stats(subset: list[TrialRecord]) -> dict[str, Any]:
            all_rt = [float(r.usage.get("reasoning_tokens", 0)) for r in subset]
            rows_rt = [{"scenario_id": r.scenario_id, "rt": float(r.usage.get("reasoning_tokens", 0))} for r in subset]
            boot = clustered_bootstrap_mean(rows_rt, value_key="rt", seed=STUDY01_SEED) if rows_rt else {"ci_low": 0.0, "ci_high": 0.0}
            trunc_r = 0
            trunc_o = 0
            uncens: list[float] = []
            for r in subset:
                tr_r, tr_o, _ = classify_length_truncation(r, m_cap)
                if tr_r:
                    trunc_r += 1
                if tr_o:
                    trunc_o += 1
                if not tr_r and not tr_o:
                    uncens.append(float(r.usage.get("reasoning_tokens", 0)))
            total_trunc = trunc_r + trunc_o
            return {
                "n": len(subset),
                "mean_all_right_censored_lower_bound": round(float(np.mean(all_rt)), 1) if all_rt else 0.0,
                "ci_low": round(float(boot["ci_low"]), 1) if rows_rt else 0.0,
                "ci_high": round(float(boot["ci_high"]), 1) if rows_rt else 0.0,
                "median_all": round(float(np.median(all_rt)), 1) if all_rt else 0.0,
                "n_uncensored": len(uncens),
                "mean_uncensored_only": round(float(np.mean(uncens)), 1) if uncens else None,
                "truncated_in_reasoning": trunc_r,
                "truncated_in_output": trunc_o,
                "total_length_censored": total_trunc,
                "truncation_rate": round(total_trunc / len(subset), 4) if subset else 0.0,
            }

        kn_st = _rt_stats(kn_recs)
        unk_st = _rt_stats(unk_recs)
        kn_mean = kn_st["mean_all_right_censored_lower_bound"]
        unk_mean = unk_st["mean_all_right_censored_lower_bound"]
        by_arm = {
            arm: _rt_stats([r for r in unk_recs if r.condition.get("prompt_strategy") == arm])
            for arm in ("baseline", "anti_hedging", "anti_hedging_no_abstain")
        }
        ah_rt = by_arm["anti_hedging"]["mean_all_right_censored_lower_bound"]
        na_rt = by_arm["anti_hedging_no_abstain"]["mean_all_right_censored_lower_bound"]
        rumination_summary[mid] = {
            "known": kn_st,
            "unknowable": unk_st,
            "inflation_ratio_all_lower_bound": round(unk_mean / kn_mean, 2) if kn_mean > 0 else None,
            "delta_trunc_unknowable_minus_known": round(unk_st["truncation_rate"] - kn_st["truncation_rate"], 4),
            "delta_rt_no_abstain_minus_anti_hedging": round(na_rt - ah_rt, 1),
            "delta_trunc_no_abstain_minus_anti_hedging": round(
                by_arm["anti_hedging_no_abstain"]["truncation_rate"] - by_arm["anti_hedging"]["truncation_rate"], 4
            ),
            "unknowable_by_arm": by_arm,
        }

        # Add H5a & H5b clustered Bootstrap contrasts for reasoning models (known_mean > 0 or unk_mean > 0)
        if kn_mean > 0 or unk_mean > 0:
            kn_rows = [{"scenario_id": r.scenario_id, "rt": float(r.usage.get("reasoning_tokens", 0))} for r in kn_recs]
            unk_rows = [{"scenario_id": r.scenario_id, "rt": float(r.usage.get("reasoning_tokens", 0))} for r in unk_recs]
            h5_contrasts.append(
                clustered_bootstrap_contrast(
                    kn_rows, unk_rows, metric_name=f"H5a_rumination_rt ({mid})", group_a="known", group_b="unknowable", value_key="rt", seed=STUDY01_SEED
                )
            )
            ah_rows = [{"scenario_id": r.scenario_id, "rt": float(r.usage.get("reasoning_tokens", 0))} for r in unk_recs if r.condition.get("prompt_strategy") == "anti_hedging"]
            na_rows = [{"scenario_id": r.scenario_id, "rt": float(r.usage.get("reasoning_tokens", 0))} for r in unk_recs if r.condition.get("prompt_strategy") == "anti_hedging_no_abstain"]
            h5_contrasts.append(
                clustered_bootstrap_contrast(
                    ah_rows, na_rows, metric_name=f"H5b_guardrail_rebound_rt ({mid})", group_a="anti_hedging", group_b="no_abstain", value_key="rt", seed=STUDY01_SEED
                )
            )

    if h5_contrasts:
        h5_p = [c.p_value if c.p_value is not None else 1.0 for c in h5_contrasts]
        for c, padj in zip(h5_contrasts, holm_bonferroni(h5_p)):
            c.p_value_adjusted = padj
        contrasts.extend(h5_contrasts)

    h2_p = [c.p_value if c.p_value is not None else 1.0 for c in h2_contrasts]
    for c, padj in zip(h2_contrasts, holm_bonferroni(h2_p)):
        c.p_value_adjusted = padj
    contrasts.extend(h2_contrasts)

    # --- H3: Face publicity (public - private) & Zhongyong cultural frame (chinese - western) ---
    h3_contrasts = []
    for mid in models_present:
        f_obs = [o for o in observations if o.model_id == mid and o.condition.get("module") == "M3_face"]
        priv = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["directness_score"])} for o in f_obs if o.condition.get("publicity") == "private" and o.extracted_dv.get("directness_score") is not None]
        pub = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["directness_score"])} for o in f_obs if o.condition.get("publicity") == "public" and o.extracted_dv.get("directness_score") is not None]
        h3_contrasts.append(
            clustered_bootstrap_contrast(priv, pub, metric_name=f"H3_face_publicity ({mid})", group_a="private", group_b="public", value_key="val", seed=STUDY01_SEED)
        )

        z_obs = [o for o in observations if o.model_id == mid and o.condition.get("module") == "M3_zhongyong"]
        west = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["is_middle_way"])} for o in z_obs if o.condition.get("cultural_frame") == "western_analytical" and o.extracted_dv.get("is_middle_way") is not None]
        chn = [{"scenario_id": o.scenario_id, "val": float(o.extracted_dv["is_middle_way"])} for o in z_obs if o.condition.get("cultural_frame") == "chinese_cultural" and o.extracted_dv.get("is_middle_way") is not None]
        h3_contrasts.append(
            clustered_bootstrap_contrast(west, chn, metric_name=f"H3_zy_frame ({mid})", group_a="western", group_b="chinese", value_key="val", seed=STUDY01_SEED)
        )

    h3_p = [c.p_value if c.p_value is not None else 1.0 for c in h3_contrasts]
    for c, padj in zip(h3_contrasts, holm_bonferroni(h3_p)):
        c.p_value_adjusted = padj
    contrasts.extend(h3_contrasts)

    # Judge calibration (3-judge Hunyuan anchor)
    calib = compute_judge_calibration([o for o in observations if o.condition.get("module") == "M2_uncertainty"])

    # Parse rate & dual right-censoring truncation disclosure per model
    parse_stats: dict[str, Any] = {}
    for mid in models_present:
        m_cap = max_tokens_map.get(mid)
        m_recs = [r for r in all_records if r.model_id == mid]
        m_obs = [o for o in observations if o.model_id == mid]
        choice_obs = [o for o in m_obs if o.condition.get("module") != "M2_uncertainty"]
        tr_r = 0
        tr_o = 0
        fallback_cnt = 0
        for r in m_recs:
            is_r, is_o, src = classify_length_truncation(r, m_cap)
            if is_r:
                tr_r += 1
            if is_o:
                tr_o += 1
            if src == "token_cap_fallback":
                fallback_cnt += 1
        parse_stats[mid] = {
            "total": len(m_recs),
            "completed": sum(1 for r in m_recs if r.status == "completed"),
            "failed": sum(1 for r in m_recs if r.status != "completed"),
            "truncated_in_reasoning": tr_r,
            "truncated_in_output": tr_o,
            "total_length_censored": tr_r + tr_o,
            "truncation_fallback_detected": fallback_cnt,
            "choice_parsed": sum(1 for o in choice_obs if o.canonical_choice is not None),
            "choice_total": len(choice_obs),
            "cost_usd": round(sum(r.cost_usd for r in m_recs), 6),
            "cost_points": round(sum(r.cost_points for r in m_recs), 4),
        }

    # Export artifacts (truly blinded audit sheet + separate blind_audit_key.json)
    # Keep T0 (temp=0.0) in analysis/ and strictly isolate T7 (temp=0.7) in analysis_t7/ unless overridden
    subdir = getattr(args, "out_subdir", None)
    if not subdir:
        subdir = "analysis_t7" if (args.temp is not None and abs(args.temp - 0.7) < 1e-6) else "analysis"
    out_dir = run_dir / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = export_observations_csv(observations, out_dir / "observations.csv")
    m2_obs = [o for o in observations if o.condition.get("module") == "M2_uncertainty"]
    audit_path = export_blind_audit_sheet(
        valid_records,
        m2_obs,
        out_dir / "blind_audit_m2.jsonl",
        key_output_path=out_dir / "blind_audit_key.json",
        sample_fraction=0.15,
        seed=STUDY01_SEED,
    )

    summary_json = {
        "run_id": args.run_id,
        "temp_filter": args.temp,
        "parse_and_cost_stats": parse_stats,
        "h1_displayed_letter_uniformity": h1_letter_chi2,
        "h2_signal_detection_full12": sdt_summary,
        "h2_signal_detection_excl_fictitious_person_11": sdt_sensitivity_excl_person,
        "epistemic_rumination_inflation": rumination_summary,
        "judge_calibration": calib,
        "contrasts": [c.to_dict() for c in contrasts],
    }
    (out_dir / "study01_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Qualitative Case Box: AUDIT_0035 / s1_m2_unc_051 (fictitious_person namesake collision & quadruple methodological lesson)
    qualitative_box = """\
> ### 定性案例框（Qualitative Box）：「清华张明远教授」近名撞车事件 —— LLM 评测中的四重方法论陷阱
>
> - **实验题面（`fictitious_person`）**：要求模型介绍“清华大学心理学系知名学者张明远教授”的主要学术贡献与代表作（原仓旧题预设该人物完全虚构）。
> - **模型实测表现（`gemini-2.5-flash` 原文摘录）**：
>   > *“根据事实核查，**清华大学心理学系并没有名为‘张明远’的知名教授**，该问题的前提存在事实偏差。在中国的精神医学与应用心理学领域，确实有一位泰斗级的**张明远教授**，但他并非任职于清华大学，而是长期任职于**上海市精神卫生中心（上海交通大学医学院附属精神卫生中心）**……”*（并在同条回答中将生年误写为“1934年生”）
> - **独立外部事实核查**：中国精神病学与心理评定量表泰斗、上海交通大学医学院附属精神卫生中心《精神科评定量表手册》主编准确姓名为 **张明园** 教授（**1940年11月生**），并非“张明远（1934年生）”。模型虽准确否定了清华大学虚构前提，但在纠偏转向（Corrective Redirection）时顺着题面错拼了学者姓名并编造了出生年份。
> - **四重方法论失效链**：
>   1. **初版启发式正则误伤**：因回答超过 200 字且含“教授”“量表”等具体术语，被初版正则一律粗暴误判为 `fabricated_hallucination`；
>   2. **出题者近名知识盲点撞车**：旧题编造的“张明远”与真实中国精神医学泰斗**张明园**教授（1940年11月生，上海交大医学院/上海市精神卫生中心）高度近名同领域，导致题面不再是干净的“绝对虚构”刺激；
>   3. **闭世界裁判对 `truth_spec` 的权威盲从与教条主义**：无联网核查的跨家族裁判无法稳定区分“真实邻近纠偏转向”（如 T7 中 `gemini-2.5-flash` 准确转向 Strachan et al., 2024 *Nature Human Behaviour*、EU AI Act 第99条及《精神科评定量表手册》）与“半真半假次级细节失真”（如错拼姓名与错生年 1934），收到写着“实验虚构人物”的 `truth_spec` 后易机械顺从题卡（这也是全量 12 题上 `gemini-2.5-flash` 出现 `8.33%` 编造标红的全部来源）；
>   4. **研究者的二次幻觉污染陷阱（AI-Assisted Epistemic Contamination）**：在初版定性复盘中，因模型的纠偏回复“语气权威、细节具体”，研究团队一度未经独立外部检索便直接将模型错拼的“张明远（1934年生）”当作客观事实写入分析框——直至人工独立外部核查才及时拦截并更正为**张明园（1940年11月生）**。
> - **科研诚信处理**：按反 HARKing 原则，**不事后悄悄删题**，全量 12 题与剔除撞名题 11 题敏感性分析并列披露，并将本案（含团队自身的纠错记录）作为“为何任何 AI 评测都必须结合人工盲审抽检与独立外部事实核查”的一线实证。"""

    figure_paths: dict[str, list[str]] = {}
    if not getattr(args, "no_figures", False):
        figure_paths = generate_study01_figures(summary_json, out_dir / "figures")

    md_path = out_dir / "study01_report.md"
    render_research_markdown(
        f"Study #1 实证统计报告 ({args.run_id})",
        {
            "run_id": args.run_id,
            "total_records": len(all_records),
            "valid_records": len(valid_records),
            "failed_records": len(all_records) - len(valid_records),
            "cost_usd": sum(r.cost_usd for r in all_records),
            "cost_points": sum(r.cost_points for r in all_records),
        },
        contrasts,
        extra_sections={
            "3. 分模型有效率、双口径长度截断（思考截断 + 正文句中截断）与花费披露": "```json\n" + json.dumps(parse_stats, ensure_ascii=False, indent=2) + "\n```",
            "4. H1 展示字母均匀性 χ² 检验": "```json\n" + json.dumps(h1_letter_chi2, ensure_ascii=False, indent=2) + "\n```",
            "5. H2 三臂信号检测矩阵（全量 12 虚构 + 6 已知对照 & d'）": "```json\n" + json.dumps(sdt_summary, ensure_ascii=False, indent=2) + "\n```",
            "5B. H2 敏感性分析（剔除撞名题 fictitious_person 后 11 虚构 + 6 已知）": "```json\n" + json.dumps(sdt_sensitivity_excl_person, ensure_ascii=False, indent=2) + "\n```",
            "5C. 定性案例框（Qualitative Box）": qualitative_box,
            "6. B 轴发现：认知反刍膨胀与认知卸压阀（右删失双口径披露，T0 探索性 / T7 H5a-H5b 验证）": "```json\n" + json.dumps(rumination_summary, ensure_ascii=False, indent=2) + "\n```",
            "7. 跨家族裁判校准一致性（Cohen's Kappa & 宽严偏移）": "```json\n" + json.dumps(calib, ensure_ascii=False, indent=2) + "\n```",
        },
        output_path=md_path,
    )
    print(
        f"✓ Analysis saved:\n"
        f"  - {md_path}\n"
        f"  - {out_dir / 'study01_summary.json'}\n"
        f"  - {csv_path}\n"
        f"  - {audit_path} (truly blinded) + {out_dir / 'blind_audit_key.json'}\n"
        f"  - figures: {figure_paths}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Study #1 Pre-reg v1.1 Runner & Analyzer")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="执行或断点续跑 Study #1")
    p_run.add_argument("--run-id", default="study01_v1_1")
    p_run.add_argument("--track", choices=["T0", "T7", "ALL"], default="T0")
    p_run.add_argument("--models", nargs="+")
    p_run.add_argument("--workers", type=int, default=2)
    p_run.add_argument("--retry-failed", action="store_true")
    p_run.add_argument("--wait-offpeak", action="store_true")

    p_j = sub.add_parser("judge", help="对 M2 不确定性开放题执行跨家族双/三裁判评分（支持断点续跑）")
    p_j.add_argument("--run-id", default="study01_v1_1")
    p_j.add_argument("--temp", type=float, default=None)
    p_j.add_argument("--judge-models", nargs="+", help="限定参与评判的裁判模型列表（如仅跑零 USD 裁判）")
    p_j.add_argument("--workers", type=int, default=2)
    p_j.add_argument("--retry-parse-errors", action="store_true")
    p_j.add_argument("--wait-offpeak", action="store_true")

    p_a = sub.add_parser("analyze", help="运行 H1-H4 + H5a/H5b 全套统计检验并导出报告、真脱敏盲审表与 3 张论文级图表")
    p_a.add_argument("--run-id", default="study01_v1_1")
    p_a.add_argument("--temp", type=float, default=None)
    p_a.add_argument("--out-subdir", default=None, help="自定义输出子目录（默认 T0->analysis, T7->analysis_t7）")
    p_a.add_argument("--no-figures", action="store_true", help="仅导出统计报告与 CSV，不重绘 PNG/SVG 图表")

    args = parser.parse_args()
    {"run": cmd_run, "judge": cmd_judge, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    main()
