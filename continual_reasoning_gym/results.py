from __future__ import annotations

from dataclasses import dataclass

from continual_reasoning_gym.metrics import (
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
        if fwt is None and self.new_task_start_scores and self.new_task_baseline_scores:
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

        return {
            'R_ii': current_task_score(self.performance_matrix),
            'ACC': average_accuracy(self.performance_matrix),
            'BWT': backward_transfer(self.performance_matrix, aggregation='final'),
            'FWT': fwt,
            'F_base': f_base,
        }
