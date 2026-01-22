import math
import re
from typing import Literal, Optional


def compute_content_correctness(answer: str, ground_truth: str) -> float:
    reward = 0.0
    if isinstance(answer, str) and len(answer) > 0:
        if answer == ground_truth:
            reward = 1.0
        elif ground_truth in answer:  # reward shaping used in ReasoningGYM
            reward = len(ground_truth) / len(answer)
    return reward


def compute_format_correctness(solution_str) -> float:
    solution_pattern = re.compile(
        r"<think>.*?</think>\s*<answer>.*?</answer>", re.DOTALL
    )
    format_match = re.fullmatch(solution_pattern, solution_str)
    if format_match:
        return 1.0
    else:
        return 0.0


def compute_score(
    data_source,  # noqa: ARG001
    solution_str,
    ground_truth,
    extra_info=None,  # noqa: ARG001
) -> float:
    format_reward = compute_format_correctness(solution_str)
    answer_pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    m = answer_pattern.search(solution_str)
    answer_str = None if not m else m.group(1).strip()
    content_reward = compute_content_correctness(answer_str, ground_truth)
    return format_reward * 0.2 + content_reward * 0.8
