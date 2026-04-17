from __future__ import annotations

from statistics import mean

MIN_TRANSFER_ROWS = 2


def _safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(mean(values))


def current_task_score(
    matrix: list[list[float | None]],
    row_idx: int = -1,
) -> float:
    if not matrix:
        return 0.0
    row = matrix[row_idx]
    task_idx = len(row) - 1 if row_idx == -1 else row_idx
    value = row[task_idx]
    if value is None:
        raise ValueError(
            'missing current-task score at '
            f'row={row_idx}, task={task_idx}'
        )
    return float(value)


def average_accuracy(
    matrix: list[list[float | None]],
    row_idx: int = -1,
) -> float:
    row = matrix[row_idx]
    values = [float(score) for score in row if score is not None]
    return _safe_mean(values)


def backward_transfer(
    matrix: list[list[float | None]],
    aggregation: str = 'final',
) -> float:
    if len(matrix) < MIN_TRANSFER_ROWS:
        return 0.0

    diagonal: list[float | None] = []
    for task_idx, row in enumerate(matrix):
        diagonal.append(row[task_idx])

    diffs: list[float] = []
    if aggregation == 'final':
        final_row = matrix[-1]
        for task_idx, base_score in enumerate(diagonal[:-1]):
            final_score = final_row[task_idx]
            if base_score is None or final_score is None:
                continue
            diffs.append(float(final_score) - float(base_score))
        return _safe_mean(diffs)

    if aggregation == 'all':
        for train_task_idx in range(1, len(matrix)):
            row = matrix[train_task_idx]
            for eval_task_idx in range(train_task_idx):
                base_score = diagonal[eval_task_idx]
                current_score = row[eval_task_idx]
                if base_score is None or current_score is None:
                    continue
                diffs.append(float(current_score) - float(base_score))
        return _safe_mean(diffs)

    raise ValueError(f'unknown aggregation: {aggregation!r}')


def forward_transfer(
    previous_scores: list[float],
    baseline_scores: list[float],
) -> float:
    if len(previous_scores) != len(baseline_scores):
        raise ValueError(
            'previous_scores and baseline_scores must have the same length'
        )
    return _safe_mean([
        float(current) - float(base)
        for current, base in zip(previous_scores, baseline_scores, strict=True)
    ])


def base_capability_forgetting(
    base_scores: list[float],
    stage0_scores: list[float],
) -> float:
    if len(base_scores) != len(stage0_scores):
        raise ValueError(
            'base_scores and stage0_scores must have the same length'
        )
    return _safe_mean([
        float(origin) - float(current)
        for origin, current in zip(stage0_scores, base_scores, strict=True)
    ])
