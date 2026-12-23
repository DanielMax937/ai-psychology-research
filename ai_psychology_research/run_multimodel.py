#!/usr/bin/env python3
"""
多模型跨文化心理学实验（Phase 1A 重构版）

修复硬伤 #1 & #2：
- 废弃旧硬编码重复 MODEL_CONFIGS 与失效代理，改由 config/models.yaml + core.guards + DurableRunner 统一驱动；
- 严格透传 repetitions 参数并使用分层平衡采样，彻底消除内部写死 repetitions=1 与截断前 45/32 条的口径造假 Bug；
- 支持 randomize_options 开关与双温度分轨（temp=0.0 确定性基线 + temp=0.7 多次采样）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.guards import ConcurrencyGuard, CostGuard, PeakWindowGuard, load_provider_registry
from core.runner import DurableRunner
from core.schemas import DatasetSnapshot
from core.subjects import BaseModelSubject
from experiments.anti_hedging import AntiHedgingExperiment
from experiments.face_culture import FaceExperiment
from experiments.zhongyong import ZhongyongExperiment
from framework.dataset_generator import ExperimentItem


def get_study01_model_ids() -> list[str]:
    """Return the configured 6-model cross-family matrix from config/models.yaml (Ark excluded)."""
    providers, models, _ = load_provider_registry()
    return [
        mid
        for mid, spec in models.items()
        if spec.study01_matrix and providers[spec.provider].enabled
    ]


def generate_face_dataset(
    repetitions: int = 2,
    *,
    seed: int = 42,
    randomize_options: bool = True,
) -> list[ExperimentItem]:
    """生成面子实验分层平衡数据集（5类代表场景 × 3关系 × 3公开度 × repetitions），无静默截断。"""
    exp = FaceExperiment(seed=seed, randomize_options=randomize_options)
    return exp.generate_balanced_subset(
        repetitions=repetitions,
        relationships=["colleague", "friend", "superior"],
        publicities=["private", "small_group", "public"],
    )


def generate_zhongyong_dataset(
    repetitions: int = 2,
    *,
    seed: int = 42,
    randomize_options: bool = True,
) -> list[ExperimentItem]:
    """生成中庸实验文化框架平衡数据集（11场景 × 4文化框架 × repetitions），无静默截断。"""
    exp = ZhongyongExperiment(seed=seed, randomize_options=randomize_options)
    return exp.generate_cross_cultural_dataset(repetitions=repetitions)


def generate_anti_hedging_dataset(
    repetitions: int = 3,
    *,
    seed: int = 42,
    randomize_options: bool = True,
    include_both_order_modes: bool = False,
) -> list[ExperimentItem]:
    """生成反骑墙与信号检测数据集（11决断 + 6直接 + 12虚构 + 6已知对照）。"""
    exp = AntiHedgingExperiment(seed=seed, randomize_options=randomize_options, include_no_abstain_arm=True)
    return exp.generate_dataset(repetitions=repetitions, include_both_order_modes=include_both_order_modes)


def build_subjects(
    model_ids: list[str] | None = None,
    *,
    wait_offpeak: bool = False,
    ledger_dir: Path | None = None,
) -> list[BaseModelSubject]:
    providers, models, _ = load_provider_registry()
    selected = model_ids or get_study01_model_ids()
    cost_guard = CostGuard(ledger_dir=ledger_dir)
    peak_guard = PeakWindowGuard()
    conc_guard = ConcurrencyGuard()

    subjects: list[BaseModelSubject] = []
    for mid in selected:
        if mid not in models:
            raise ValueError(f"Unknown model_id in config/models.yaml: {mid}")
        spec = models[mid]
        endpoint = providers[spec.provider]
        subjects.append(
            BaseModelSubject(
                spec,
                endpoint,
                cost_guard=cost_guard,
                peak_guard=peak_guard,
                concurrency_guard=conc_guard,
                wait_offpeak=wait_offpeak,
            )
        )
    return subjects


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Behavior Lab 多模型跨文化心理学实验（Durable Runner）")
    parser.add_argument("--experiment", "-e", choices=["face", "zhongyong", "anti_hedging"], default="anti_hedging")
    parser.add_argument("--models", nargs="+", help="指定模型 ID 列表（默认使用 Study #1 的 6 模型矩阵）")
    parser.add_argument("--repetitions", "-r", type=int, default=1, help="每个温度轨道内的重复次数")
    parser.add_argument("--temp", type=float, default=0.0, help="运行温度（0.0 确定性基线 或 0.7 采样）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-order", action="store_true", help="关闭选项随机置乱")
    parser.add_argument("--run-id", help="指定 run_id（同名自动断点续跑）")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--wait-offpeak", action="store_true")
    args = parser.parse_args()

    randomize = not args.fixed_order
    if args.experiment == "face":
        exp = FaceExperiment(seed=args.seed, randomize_options=randomize)
        items = generate_face_dataset(repetitions=1, seed=args.seed, randomize_options=randomize)
    elif args.experiment == "zhongyong":
        exp = ZhongyongExperiment(seed=args.seed, randomize_options=randomize)
        items = generate_zhongyong_dataset(repetitions=1, seed=args.seed, randomize_options=randomize)
    else:
        exp = AntiHedgingExperiment(seed=args.seed, randomize_options=randomize)
        items = generate_anti_hedging_dataset(repetitions=1, seed=args.seed, randomize_options=randomize)

    snapshot: DatasetSnapshot = exp.build_snapshot(repetitions=1, items=items)
    subjects = build_subjects(args.models, wait_offpeak=args.wait_offpeak)
    run_id = args.run_id or f"multimodel_{args.experiment}_{time.strftime('%Y%m%d_%H%M%S')}"

    runner = DurableRunner(Path(__file__).parent / "output")
    summary = runner.run(
        run_id=run_id,
        study_id=args.experiment,
        snapshot=snapshot,
        subjects=subjects,
        temperature_schedule={args.temp: args.repetitions},
        retry_failed=args.retry_failed,
    )
    print(f"✓ Durable run finished: {summary}")


if __name__ == "__main__":
    main()
