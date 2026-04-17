from __future__ import annotations

import json
from typing import TYPE_CHECKING

from continual_reasoning_gym.base_ability import (
    ordered_score_vector,
    summarize_base_ability,
)

from .results import BenchmarkResultBundle

if TYPE_CHECKING:
    from pathlib import Path


def extract_base_ability_payload(
    payload: dict[str, object],
) -> dict[str, object] | None:
    base_payload = payload.get('base_ability')
    if isinstance(base_payload, dict):
        task_names = list(base_payload.get('task_names', []))
        current_score_payload = base_payload.get('scores', [])
        if isinstance(current_score_payload, dict):
            task_names, current_scores = ordered_score_vector(
                current_score_payload,
                suite_ids=task_names or None,
            )
        else:
            current_scores = list(current_score_payload)
        stage0_scores = base_payload.get('stage0_scores')
        if isinstance(stage0_scores, dict):
            _, stage0_scores = ordered_score_vector(
                stage0_scores,
                suite_ids=task_names or None,
            )
        summary = summarize_base_ability(
            current_scores,
            stage0_scores=(
                None if stage0_scores is None else list(stage0_scores)
            ),
            forgetting_value=base_payload.get('forgetting'),
        ).as_dict()
        return {
            'task_names': task_names,
            'scores': current_scores,
            'stage0_scores': stage0_scores,
            'summary': summary,
        }

    current_scores = payload.get('base_scores')
    if current_scores is None:
        return None

    current_scores = list(current_scores)
    stage0_scores = payload.get('base_stage0_scores')
    task_names = list(
        payload.get(
            'base_task_names',
            payload.get('base_ability_task_names', []),
        )
    )
    summary = summarize_base_ability(
        current_scores,
        stage0_scores=None if stage0_scores is None else list(stage0_scores),
        forgetting_value=payload.get('f_base_value'),
    ).as_dict()
    return {
        'task_names': task_names,
        'scores': current_scores,
        'stage0_scores': stage0_scores,
        'summary': summary,
    }


def normalize_osft_offline_payload(
    payload: dict[str, object],
) -> dict[str, object]:
    bundle = BenchmarkResultBundle(
        method_id='osft',
        task_names=list(payload['task_names']),
        performance_matrix=list(payload['perf_matrix']),
        fwt_value=payload.get('metrics', {}).get('zero_shot_forward_transfer'),
    )
    return {
        'method_id': 'osft',
        'source_format': 'mllm-crl-osft-offline-hf',
        'task_names': payload['task_names'],
        'performance_matrix': payload['perf_matrix'],
        'summary': bundle.summarize(),
        'raw_metrics': payload.get('metrics', {}),
        'base_ability': extract_base_ability_payload(payload),
    }


def normalize_checkpoint_cl_payload(
    method_id: str,
    payload: dict[str, object],
) -> dict[str, object]:
    bundle = BenchmarkResultBundle(
        method_id=method_id,
        task_names=list(payload['tasks']),
        performance_matrix=list(payload['perf']),
        fwt_value=payload.get('cl_metrics', {}).get(
            'zero_shot_forward_transfer'
        ),
    )
    return {
        'method_id': method_id,
        'source_format': 'checkpoint-cl-eval',
        'task_names': payload['tasks'],
        'performance_matrix': payload['perf'],
        'summary': bundle.summarize(),
        'raw_metrics': payload.get('cl_metrics', {}),
        'base_ability': extract_base_ability_payload(payload),
    }


def normalize_method_payload(
    method_id: str,
    payload: dict[str, object],
) -> dict[str, object]:
    if 'perf' in payload and 'cl_metrics' in payload:
        return normalize_checkpoint_cl_payload(method_id, payload)
    if (
        method_id == 'osft'
        and 'perf_matrix' in payload
        and 'metrics' in payload
    ):
        return normalize_osft_offline_payload(payload)
    raise ValueError(
        f'unsupported normalization payload for method {method_id}: '
        f'{sorted(payload.keys())}'
    )


def write_normalized_outputs(
    method_id: str,
    payload: dict[str, object],
    *,
    normalized_output_path: Path,
    summary_output_path: Path,
) -> dict[str, object]:
    normalized = normalize_method_payload(method_id, payload)
    normalized_output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_output_path.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    summary_output_path.write_text(
        json.dumps(normalized['summary'], ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return normalized
