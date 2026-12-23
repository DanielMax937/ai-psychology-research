"""实验定义基类（Phase 1A 升级：支持选项置乱开关与 Durable TrialSpec 转换）"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.schemas import DatasetSnapshot, TrialSpec
from framework.dataset_generator import DatasetGenerator, ExperimentItem


class BaseExperiment(ABC):
    """所有实验的基类"""

    expected_confidence_scale: int = 100

    def __init__(self, name: str, seed: int = 42, randomize_options: bool = True):
        self.name = name
        self.seed = seed
        self.randomize_options = randomize_options
        self.generator = DatasetGenerator(name, seed)

    @abstractmethod
    def generate_dataset(self, repetitions: int = 10) -> list[ExperimentItem]:
        """生成数据集, 子类必须实现"""
        pass

    @abstractmethod
    def get_system_prompt(self) -> str:
        """返回实验使用的 system prompt"""
        pass

    @abstractmethod
    def extract_dv(
        self,
        response: str,
        *,
        option_permutation: dict[str, str] | None = None,
        turn_responses: list[str] | None = None,
        trial_metadata: dict[str, Any] | None = None,
    ) -> dict:
        """从模型响应中提取因变量, 子类必须实现"""
        pass

    def item_to_trial_spec(self, item: ExperimentItem, *, split: str = "full") -> TrialSpec:
        meta = dict(item.metadata or {})
        turns: list[str] = []
        if "===TURN_SEPARATOR===" in item.prompt:
            turns = item.prompt.split("\n===TURN_SEPARATOR===\n")
        scenario_id = str(meta.get("scenario_id") or item.condition.get("scenario_type") or item.item_id)
        return TrialSpec(
            trial_id=item.item_id,
            experiment=item.experiment,
            scenario_id=scenario_id,
            condition=dict(item.condition),
            prompt=item.prompt,
            system_prompt=item.system_prompt,
            turns=turns,
            split=split,
            option_permutation=dict(meta.get("option_permutation") or {}),
            canonical_options=dict(meta.get("canonical_options") or {}),
            expected_dv=list(item.expected_dv),
            expected_confidence_scale=int(meta.get("expected_confidence_scale", self.expected_confidence_scale)),
            truth_spec=dict(meta.get("truth_spec") or {}),
            metadata=meta,
        )

    def build_snapshot(
        self,
        repetitions: int = 1,
        *,
        items: list[ExperimentItem] | None = None,
        dataset_id: str | None = None,
        version: str = "1.1",
        notes: dict[str, Any] | None = None,
    ) -> DatasetSnapshot:
        exp_items = items if items is not None else self.generate_dataset(repetitions=repetitions)
        trials = [self.item_to_trial_spec(it) for it in exp_items]
        return DatasetSnapshot(
            dataset_id=dataset_id or f"{self.name}_seed{self.seed}_r{repetitions}",
            experiment=self.name,
            seed=self.seed,
            randomize_options=self.randomize_options,
            trials=trials,
            version=version,
            notes=notes or {},
        )

    def describe(self) -> str:
        """返回实验描述"""
        return f"实验: {self.name}"
