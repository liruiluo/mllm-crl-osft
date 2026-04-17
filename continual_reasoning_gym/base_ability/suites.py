from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class ExternalAbilitySuiteSpec:
    suite_id: str
    display_name: str
    aliases: tuple[str, ...] = ()
    metric_name: str = 'accuracy'
    lm_eval_task_name: str | None = None
    lm_eval_metric_keys: tuple[str, ...] = ('accuracy',)


EXTERNAL_ABILITY_SUITES = (
    ExternalAbilitySuiteSpec(
        suite_id='hellaswag',
        display_name='HellaSwag',
        lm_eval_task_name='hellaswag',
        lm_eval_metric_keys=(
            'acc_norm,none',
            'acc_norm',
            'acc,none',
            'acc',
        ),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='truthfulqa',
        display_name='TruthfulQA',
        aliases=('truthfulqa_mc2',),
        lm_eval_task_name='truthfulqa_mc2',
        lm_eval_metric_keys=(
            'acc_norm,none',
            'acc_norm',
            'acc,none',
            'acc',
        ),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='gsm8k',
        display_name='GSM8K',
        aliases=('grade_school_math_8k',),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='mmlu',
        display_name='MMLU',
        aliases=('mmlu_pro',),
        lm_eval_task_name='mmlu',
        lm_eval_metric_keys=('acc,none', 'acc'),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='bbh',
        display_name='BBH',
        aliases=('big_bench_hard',),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='gpqa',
        display_name='GPQA',
        aliases=('gpqa_diamond',),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='humaneval',
        display_name='HumanEval',
        lm_eval_task_name='humaneval',
        lm_eval_metric_keys=(
            'pass@1,create_test',
            'pass@1',
            'pass@1,none',
        ),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='ifeval',
        display_name='IFEval',
        lm_eval_task_name='ifeval',
        lm_eval_metric_keys=(
            'prompt_level_strict_acc,none',
            'prompt_level_strict_acc',
            'inst_level_strict_acc,none',
            'inst_level_strict_acc',
        ),
    ),
    ExternalAbilitySuiteSpec(
        suite_id='winogrande',
        display_name='WinoGrande',
        lm_eval_task_name='winogrande',
        lm_eval_metric_keys=('acc,none', 'acc'),
    ),
)

DEFAULT_EXTERNAL_SUITE_IDS = (
    'hellaswag',
    'truthfulqa',
    'mmlu',
    'ifeval',
    'winogrande',
    'humaneval',
)


def suite_spec_map() -> dict[str, ExternalAbilitySuiteSpec]:
    mapping: dict[str, ExternalAbilitySuiteSpec] = {}
    for spec in EXTERNAL_ABILITY_SUITES:
        mapping[spec.suite_id] = spec
        for alias in spec.aliases:
            mapping[alias] = spec
    return mapping


def normalize_suite_id(name: str) -> str:
    normalized = str(name).strip().lower()
    if not normalized:
        raise ValueError('suite name must be non-empty')
    mapping = suite_spec_map()
    if normalized not in mapping:
        raise ValueError(
            f'unknown external ability suite: {name!r}; '
            'known='
            f'{sorted({spec.suite_id for spec in EXTERNAL_ABILITY_SUITES})}'
        )
    return mapping[normalized].suite_id


def get_suite_spec(name: str) -> ExternalAbilitySuiteSpec:
    normalized = str(name).strip().lower()
    if not normalized:
        raise ValueError('suite name must be non-empty')
    mapping = suite_spec_map()
    if normalized not in mapping:
        raise ValueError(
            f'unknown external ability suite: {name!r}; '
            'known='
            f'{sorted({spec.suite_id for spec in EXTERNAL_ABILITY_SUITES})}'
        )
    return mapping[normalized]


def resolve_lm_eval_task_name(name: str) -> str:
    spec = get_suite_spec(name)
    if spec.lm_eval_task_name is None:
        raise ValueError(
            f'lm-eval task mapping missing for suite: {spec.suite_id!r}'
        )
    return spec.lm_eval_task_name


def resolve_lm_eval_metric_keys(name: str) -> tuple[str, ...]:
    return get_suite_spec(name).lm_eval_metric_keys


def resolve_suite_ids(
    suite_ids: list[str] | tuple[str, ...] | None,
) -> list[str]:
    requested = suite_ids if suite_ids else DEFAULT_EXTERNAL_SUITE_IDS
    resolved: list[str] = []
    seen: set[str] = set()
    for name in requested:
        suite_id = normalize_suite_id(name)
        if suite_id in seen:
            continue
        resolved.append(suite_id)
        seen.add(suite_id)
    return resolved


def ordered_score_vector(
    score_map: Mapping[str, float],
    *,
    suite_ids: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], list[float]]:
    canonical_scores = {
        normalize_suite_id(name): float(score)
        for name, score in score_map.items()
    }
    resolved_suite_ids = resolve_suite_ids(suite_ids)
    missing = [
        suite_id
        for suite_id in resolved_suite_ids
        if suite_id not in canonical_scores
    ]
    if missing:
        raise ValueError(
            f'missing external ability scores for suites: {missing}'
        )
    return resolved_suite_ids, [
        canonical_scores[suite_id] for suite_id in resolved_suite_ids
    ]


def build_external_score_template(
    suite_ids: list[str] | tuple[str, ...] | None = None,
) -> dict[str, float | None]:
    resolved_suite_ids = resolve_suite_ids(suite_ids)
    return dict.fromkeys(resolved_suite_ids)


def build_external_base_ability_template(
    *,
    suite_ids: list[str] | tuple[str, ...] | None = None,
    source_family: str = 'external_generic',
    probe_set: str = 'custom',
) -> dict[str, object]:
    resolved_suite_ids = resolve_suite_ids(suite_ids)
    return {
        'source_family': str(source_family),
        'probe_set': str(probe_set),
        'suite_ids': resolved_suite_ids,
        'current_scores': build_external_score_template(resolved_suite_ids),
        'stage0_scores': build_external_score_template(resolved_suite_ids),
        'forgetting': None,
    }
