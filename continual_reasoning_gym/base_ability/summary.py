from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

DEFAULT_BASE_ABILITY_TASKS = (
    'gsm8k',
    'humaneval',
    'ifeval',
    'mmlu_pro',
)


def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(mean(values))


def average_base_ability_score(scores: list[float]) -> float:
    return safe_mean([float(score) for score in scores])


def base_ability_retention(
    current_scores: list[float],
    stage0_scores: list[float],
) -> float | None:
    if len(current_scores) != len(stage0_scores):
        raise ValueError(
            'current_scores and stage0_scores must have the same length'
        )
    ratios = [
        float(current) / float(origin)
        for current, origin in zip(current_scores, stage0_scores, strict=True)
        if float(origin) > 0.0
    ]
    if not ratios:
        return None
    return safe_mean(ratios)


@dataclass(frozen=True)
class BaseAbilitySummary:
    average_score: float
    average_stage0_score: float | None = None
    forgetting: float | None = None
    retention: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return {
            'average_score': self.average_score,
            'average_stage0_score': self.average_stage0_score,
            'forgetting': self.forgetting,
            'retention': self.retention,
        }


def summarize_base_ability(
    current_scores: list[float],
    *,
    stage0_scores: list[float] | None = None,
    forgetting_value: float | None = None,
) -> BaseAbilitySummary:
    average_score = average_base_ability_score(current_scores)
    average_stage0_score = None
    retention = None

    if stage0_scores is not None:
        average_stage0_score = average_base_ability_score(stage0_scores)
        retention = base_ability_retention(current_scores, stage0_scores)

    return BaseAbilitySummary(
        average_score=average_score,
        average_stage0_score=average_stage0_score,
        forgetting=forgetting_value,
        retention=retention,
    )
