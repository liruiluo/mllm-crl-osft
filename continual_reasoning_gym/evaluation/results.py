from __future__ import annotations

from dataclasses import dataclass

from continual_reasoning_gym.base_ability import summarize_base_ability

from .metrics import (
    average_accuracy,
    backward_transfer,
    base_capability_forgetting,
    current_task_score,
    forward_transfer,
)


@dataclass(frozen=True)
class BenchmarkResultBundle:
    method_id: str
    task_names: list[str]
    performance_matrix: list[list[float | None]]
    base_scores: list[float] | None = None
    base_stage0_scores: list[float] | None = None
    new_task_start_scores: list[float] | None = None
    new_task_baseline_scores: list[float] | None = None
    fwt_value: float | None = None
    f_base_value: float | None = None

    def summarize(self) -> dict[str, float | None]:
        fwt = self.fwt_value
        if (
            fwt is None
            and self.new_task_start_scores
            and self.new_task_baseline_scores
        ):
            fwt = forward_transfer(
                self.new_task_start_scores,
                self.new_task_baseline_scores,
            )

        f_base = self.f_base_value
        if f_base is None and self.base_scores and self.base_stage0_scores:
            f_base = base_capability_forgetting(
                self.base_scores,
                self.base_stage0_scores,
            )

        base_summary = None
        if self.base_scores:
            base_summary = summarize_base_ability(
                self.base_scores,
                stage0_scores=self.base_stage0_scores,
                forgetting_value=f_base,
            ).as_dict()

        return {
            'R_ii': current_task_score(self.performance_matrix),
            'ACC': average_accuracy(self.performance_matrix),
            'BWT': backward_transfer(
                self.performance_matrix,
                aggregation='final',
            ),
            'FWT': fwt,
            'F_base': f_base,
            'BaseAvg': (
                None if base_summary is None else base_summary['average_score']
            ),
            'BaseStage0Avg': (
                None
                if base_summary is None
                else base_summary['average_stage0_score']
            ),
            'BaseRetention': (
                None if base_summary is None else base_summary['retention']
            ),
        }
