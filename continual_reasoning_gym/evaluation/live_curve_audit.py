from __future__ import annotations

import re
from dataclasses import asdict, dataclass

ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
STEP_SCORE_RE = re.compile(
    r'\bstep:(\d+)\b.*?critic/score/mean:([0-9.]+)'
)
STEP_VAL_RE = re.compile(
    r'\bstep:(\d+)\b.*?val-core/reasoning_gym/acc/mean@1:([0-9.]+)'
)
TASK_SWITCH_RE = re.compile(
    r'\[CRL\] step (\d+): switch task ([^ ]+) -> ([^ ]+) \((\d+)/(\d+)\)'
)
MIN_POINTS_FOR_TREND = 3


@dataclass(frozen=True)
class TaskSwitchEvent:
    switch_step: int
    previous_task: str
    next_task: str
    ordinal: int
    total: int


@dataclass(frozen=True)
class TaskCurveSegment:
    task_name: str
    start_step: int
    end_step: int
    num_points: int
    first_score: float
    last_score: float
    max_score: float
    min_score: float
    score_delta: float
    score_range: float
    latest_val_acc: float | None
    assessment: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub('', text)


def parse_step_scores(text: str) -> dict[int, float]:
    clean = strip_ansi(text)
    return {
        int(step): float(score)
        for step, score in STEP_SCORE_RE.findall(clean)
    }


def parse_val_scores(text: str) -> dict[int, float]:
    clean = strip_ansi(text)
    return {
        int(step): float(score)
        for step, score in STEP_VAL_RE.findall(clean)
    }


def parse_task_switches(text: str) -> list[TaskSwitchEvent]:
    clean = strip_ansi(text)
    return [
        TaskSwitchEvent(
            switch_step=int(step),
            previous_task=previous_task,
            next_task=next_task,
            ordinal=int(ordinal),
            total=int(total),
        )
        for (
            step,
            previous_task,
            next_task,
            ordinal,
            total,
        ) in TASK_SWITCH_RE.findall(clean)
    ]


def assess_segment(
    *,
    score_delta: float,
    score_range: float,
    num_points: int,
    flat_range_threshold: float,
    flat_delta_threshold: float,
) -> str:
    if num_points < MIN_POINTS_FOR_TREND:
        return 'insufficient_points'
    if (
        score_range < flat_range_threshold
        and abs(score_delta) < flat_delta_threshold
    ):
        return 'near_flat'
    if score_delta > flat_delta_threshold:
        return 'rising'
    if score_delta < -flat_delta_threshold:
        return 'falling'
    return 'mixed'


def build_task_curve_segments(
    *,
    text: str,
    flat_range_threshold: float = 0.03,
    flat_delta_threshold: float = 0.03,
) -> list[TaskCurveSegment]:
    step_scores = parse_step_scores(text)
    if not step_scores:
        return []
    val_scores = parse_val_scores(text)
    switches = parse_task_switches(text)
    sorted_steps = sorted(step_scores)
    latest_step = sorted_steps[-1]
    segments: list[TaskCurveSegment] = []

    if not switches:
        points = [step_scores[step] for step in sorted_steps]
        score_delta = points[-1] - points[0]
        score_range = max(points) - min(points)
        segments.append(
            TaskCurveSegment(
                task_name='unknown',
                start_step=sorted_steps[0],
                end_step=latest_step,
                num_points=len(points),
                first_score=points[0],
                last_score=points[-1],
                max_score=max(points),
                min_score=min(points),
                score_delta=score_delta,
                score_range=score_range,
                latest_val_acc=val_scores.get(latest_step),
                assessment=assess_segment(
                    score_delta=score_delta,
                    score_range=score_range,
                    num_points=len(points),
                    flat_range_threshold=flat_range_threshold,
                    flat_delta_threshold=flat_delta_threshold,
                ),
            )
        )
        return segments

    segment_specs: list[tuple[str, int, int]] = []
    first_switch = switches[0]
    segment_specs.append(
        (
            first_switch.previous_task,
            sorted_steps[0],
            first_switch.switch_step,
        )
    )
    for index, switch in enumerate(switches):
        start_step = switch.switch_step + 1
        if start_step > latest_step:
            break
        end_step = (
            switches[index + 1].switch_step
            if index + 1 < len(switches)
            else latest_step
        )
        segment_specs.append((switch.next_task, start_step, end_step))

    for task_name, start_step, end_step in segment_specs:
        included_steps = [
            step
            for step in sorted_steps
            if start_step <= step <= end_step
        ]
        if not included_steps:
            continue
        points = [step_scores[step] for step in included_steps]
        score_delta = points[-1] - points[0]
        score_range = max(points) - min(points)
        segments.append(
            TaskCurveSegment(
                task_name=task_name,
                start_step=included_steps[0],
                end_step=included_steps[-1],
                num_points=len(included_steps),
                first_score=points[0],
                last_score=points[-1],
                max_score=max(points),
                min_score=min(points),
                score_delta=score_delta,
                score_range=score_range,
                latest_val_acc=val_scores.get(end_step),
                assessment=assess_segment(
                    score_delta=score_delta,
                    score_range=score_range,
                    num_points=len(included_steps),
                    flat_range_threshold=flat_range_threshold,
                    flat_delta_threshold=flat_delta_threshold,
                ),
            )
        )
    return segments


def audit_live_task_curves(
    *,
    text: str,
    flat_range_threshold: float = 0.03,
    flat_delta_threshold: float = 0.03,
) -> dict[str, object]:
    segments = build_task_curve_segments(
        text=text,
        flat_range_threshold=flat_range_threshold,
        flat_delta_threshold=flat_delta_threshold,
    )
    step_scores = parse_step_scores(text)
    val_scores = parse_val_scores(text)
    switches = parse_task_switches(text)
    latest_step = max(step_scores) if step_scores else None
    near_flat_tasks = [
        segment.task_name
        for segment in segments
        if segment.assessment == 'near_flat'
    ]
    return {
        'latest_step': latest_step,
        'num_switches': len(switches),
        'task_switches': [asdict(item) for item in switches],
        'segments': [segment.as_dict() for segment in segments],
        'val_steps': dict(sorted(val_scores.items())),
        'near_flat_tasks': near_flat_tasks,
    }
