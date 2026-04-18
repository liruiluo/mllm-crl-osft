from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from continual_reasoning_gym.integration.vlm_suite_bridge import (
    build_vlm_stage_end_eval_payload_from_eval_artifacts,
    build_vlm_suite_stage_specs,
    write_vlm_family_result_outputs,
)


@dataclass(frozen=True)
class VlmSuiteLaneStage:
    stage_id: str
    title: str
    external_task_name: str
    eval_script_path: Path
    artifact_root: Path
    eval_output_path: Path
    stage_payload_path: Path

    def as_dict(self) -> dict[str, object]:
        return {
            'stage_id': self.stage_id,
            'title': self.title,
            'external_task_name': self.external_task_name,
            'eval_script_path': str(self.eval_script_path),
            'artifact_root': str(self.artifact_root),
            'eval_output_path': str(self.eval_output_path),
            'stage_payload_path': str(self.stage_payload_path),
        }


def build_vlm_suite_lane_manifest(
    *,
    eval_root: Path,
    output_root: Path,
) -> dict[str, object]:
    eval_root = eval_root.resolve()
    output_root = output_root.resolve()
    eval_script_path = eval_root / 'evaluation' / 'eval_model.py'
    stage_payload_root = output_root / 'stage_payloads'
    stages = [
        VlmSuiteLaneStage(
            stage_id=stage.stage_id,
            title=stage.title,
            external_task_name=stage.external_task_names[0],
            eval_script_path=eval_script_path,
            artifact_root=output_root / stage.stage_id,
            eval_output_path=(output_root / stage.stage_id / 'eval_output.jsonl'),
            stage_payload_path=stage_payload_root / f'{stage.stage_id}.json',
        )
        for stage in build_vlm_suite_stage_specs()
    ]
    return {
        'suite_id': 'vlm',
        'source_format': 'vlm_suite_lane_manifest_v1',
        'eval_root': str(eval_root),
        'output_root': str(output_root),
        'stage_order': [stage.stage_id for stage in stages],
        'stages': [stage.as_dict() for stage in stages],
        'family_result_path': str(output_root / 'family' / 'benchmark_result.json'),
        'family_summary_path': str(output_root / 'family' / 'benchmark_summary.json'),
    }


def write_vlm_suite_lane_manifest(
    manifest: dict[str, object],
    output_path: Path,
) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return manifest


def validate_vlm_suite_lane_manifest(
    manifest: dict[str, object],
) -> dict[str, object]:
    if manifest.get('source_format') != 'vlm_suite_lane_manifest_v1':
        raise ValueError(
            'expected vlm_suite_lane_manifest_v1, got '
            f'{manifest.get("source_format")!r}'
        )
    expected_stage_order = [
        stage.stage_id
        for stage in build_vlm_suite_stage_specs()
    ]
    stage_order = [str(stage_id) for stage_id in list(manifest['stage_order'])]
    if stage_order != expected_stage_order:
        raise ValueError(
            'VLM suite lane manifest stage_order drifted from the '
            'benchmark-owned first-wave order: '
            f'expected {expected_stage_order!r}, got {stage_order!r}'
        )

    stage_summaries: list[dict[str, object]] = []
    for stage_id in stage_order:
        stage = _resolve_lane_stage(manifest, stage_id=stage_id)
        eval_script_path = Path(str(stage['eval_script_path']))
        eval_output_path = Path(str(stage['eval_output_path']))
        stage_payload_path = Path(str(stage['stage_payload_path']))
        stage_summaries.append(
            {
                'stage_id': stage_id,
                'artifact_root': str(Path(str(stage['artifact_root']))),
                'eval_script_path': str(eval_script_path),
                'eval_script_exists': eval_script_path.is_file(),
                'eval_output_exists': eval_output_path.is_file(),
                'stage_payload_exists': stage_payload_path.exists(),
                'materializable': eval_output_path.is_file(),
            }
        )
    return {
        'suite_id': str(manifest['suite_id']),
        'output_root': str(manifest['output_root']),
        'stage_order': stage_order,
        'stages': stage_summaries,
        'materializable': all(
            bool(stage_summary['materializable'])
            for stage_summary in stage_summaries
        ),
    }


def materialize_vlm_suite_lane(
    manifest: dict[str, object],
) -> dict[str, object]:
    if manifest.get('source_format') != 'vlm_suite_lane_manifest_v1':
        raise ValueError(
            'expected vlm_suite_lane_manifest_v1, got '
            f'{manifest.get("source_format")!r}'
        )
    stage_payloads: list[dict[str, object]] = []
    seen_task_scores: dict[str, float] = {}
    for stage in list(manifest['stages']):
        if not isinstance(stage, dict):
            raise TypeError(f'expected stage mapping, got {type(stage)!r}')
        stage_payload = build_vlm_stage_end_eval_payload_from_eval_artifacts(
            stage_id=str(stage['stage_id']),
            eval_output_path=Path(str(stage['eval_output_path'])),
            seen_task_scores=seen_task_scores,
        )
        stage_payload_path = Path(str(stage['stage_payload_path']))
        stage_payload_path.parent.mkdir(parents=True, exist_ok=True)
        stage_payload_path.write_text(
            json.dumps(stage_payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        seen_task_scores.update(
            {
                str(task_name): float(score)
                for task_name, score in dict(stage_payload['seen_task_scores']).items()
            }
        )
        stage_payloads.append(stage_payload)

    family_result = write_vlm_family_result_outputs(
        stage_payloads,
        normalized_output_path=Path(str(manifest['family_result_path'])),
        summary_output_path=Path(str(manifest['family_summary_path'])),
    )
    return {
        'manifest': manifest,
        'stage_payloads': stage_payloads,
        'family_result': family_result,
    }


def _resolve_lane_stage(
    manifest: dict[str, object],
    *,
    stage_id: str,
) -> dict[str, object]:
    stages = list(manifest['stages'])
    for stage in stages:
        if isinstance(stage, dict) and str(stage.get('stage_id')) == stage_id:
            return stage
    raise ValueError(f'unknown VLM suite lane stage_id: {stage_id!r}')
