from __future__ import annotations

import re
from typing import Any

CHOICE_PATTERN = re.compile(r'\b([A-D])\b', re.IGNORECASE)
ANSWER_TAG_PATTERN = re.compile(
    r'<answer>\s*([A-D])\s*</answer>',
    re.IGNORECASE | re.DOTALL,
)
LABELED_ANSWER_PATTERN = re.compile(
    r'(?:final\s+answer|answer|choice|option)\s*(?:is|:)?\s*'
    r'[\(\[]?([A-D])[\)\]]?',
    re.IGNORECASE,
)
BOXED_PATTERN = re.compile(r'\\boxed\{\s*([A-D])\s*\}', re.IGNORECASE)


def normalize_choice(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in {'A', 'B', 'C', 'D'}:
        return text
    match = CHOICE_PATTERN.search(text)
    if match is None:
        return None
    return match.group(1).upper()


def extract_choice(solution_str: str) -> str | None:
    text = solution_str.strip()
    for pattern in (
        ANSWER_TAG_PATTERN,
        BOXED_PATTERN,
        LABELED_ANSWER_PATTERN,
    ):
        matches = list(pattern.finditer(text))
        if matches:
            return matches[-1].group(1).upper()
    tail = text[-240:]
    matches = list(CHOICE_PATTERN.finditer(tail))
    if not matches:
        return None
    return matches[-1].group(1).upper()


def has_answer_tags(solution_str: str) -> bool:
    lower = solution_str.lower()
    return '<answer>' in lower and '</answer>' in lower


def compute_score(
    data_source: str | None = None,
    solution_str: str = '',
    ground_truth: str | None = None,
    extra_info: dict[str, Any] | None = None,
    format_weight: float = 0.2,
) -> float:
    del data_source, extra_info
    pred = extract_choice(solution_str)
    truth = normalize_choice(ground_truth)
    content_score = 1.0 if pred is not None and pred == truth else 0.0
    format_score = 1.0 if has_answer_tags(solution_str) else 0.0
    content_weight = 1.0 - format_weight
    return format_weight * format_score + content_weight * content_score


def run_visulogic_verl_reward_self_test() -> dict[str, object]:
    cases = [
        ('<think>x</think><answer>D</answer>', 'D', 1.0),
        ('<think>x</think><answer>A</answer>', 'D', 0.2),
        ('reasoning only', 'D', 0.0),
        ('The answer is B.', 'B', 0.8),
    ]
    results = []
    for solution, truth, expected in cases:
        score = compute_score(solution_str=solution, ground_truth=truth)
        results.append(
            {
                'solution': solution,
                'ground_truth': truth,
                'score': score,
                'expected': expected,
                'passed': abs(score - expected) < 1e-9,
            }
        )
    passed = all(item['passed'] for item in results)
    return {'passed': passed, 'cases': results}


if __name__ == '__main__':
    import json

    print(
        json.dumps(
            run_visulogic_verl_reward_self_test(),
            ensure_ascii=False,
            indent=2,
        )
    )
