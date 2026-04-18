from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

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
    eval_input_path: Path
    eval_output_path: Path
    eval_log_path: Path
    stage_payload_path: Path

    def as_dict(self) -> dict[str, object]:
        return {
            'stage_id': self.stage_id,
            'title': self.title,
            'external_task_name': self.external_task_name,
            'eval_script_path': str(self.eval_script_path),
            'artifact_root': str(self.artifact_root),
            'eval_input_path': str(self.eval_input_path),
            'eval_output_path': str(self.eval_output_path),
            'eval_log_path': str(self.eval_log_path),
            'stage_payload_path': str(self.stage_payload_path),
        }


def prepare_vlm_suite_stage_inputs(
    manifest: dict[str, object],
    *,
    source_data_path: Path,
    source_images_dir: Path | None = None,
) -> dict[str, object]:
    if manifest.get('source_format') != 'vlm_suite_lane_manifest_v1':
        raise ValueError(
            'expected vlm_suite_lane_manifest_v1, got '
            f'{manifest.get("source_format")!r}'
        )
    source_data_path = source_data_path.resolve()
    resolved_source_images_dir = (
        source_images_dir.resolve()
        if source_images_dir is not None
        else source_data_path.resolve().parent / 'images'
    )
    if not source_data_path.is_file():
        raise FileNotFoundError(f'missing VisuLogic source data.jsonl: {source_data_path}')
    if not resolved_source_images_dir.is_dir():
        raise FileNotFoundError(
            f'missing VisuLogic source images dir: {resolved_source_images_dir}'
        )

    source_rows = _load_vlm_source_rows(source_data_path)
    rows_by_title = {
        stage.title: [
            row
            for row in source_rows
            if str(row['tag']) == stage.title
        ]
        for stage in build_vlm_suite_stage_specs()
    }
    missing_titles = [
        title
        for title, rows in rows_by_title.items()
        if not rows
    ]
    if missing_titles:
        raise ValueError(
            'VisuLogic source data is missing selected first-wave titles: '
            f'{missing_titles}'
        )

    prepared_stages: list[dict[str, object]] = []
    included_titles: list[str] = []
    for stage_spec in build_vlm_suite_stage_specs():
        included_titles.append(stage_spec.title)
        lane_stage = _resolve_lane_stage(manifest, stage_id=stage_spec.stage_id)
        artifact_root = Path(str(lane_stage['artifact_root']))
        eval_input_path = Path(str(lane_stage['eval_input_path']))
        stage_rows = [
            row
            for row in source_rows
            if str(row['tag']) in included_titles
        ]
        if eval_input_path.exists():
            raise FileExistsError(
                'eval_input_path already exists; refuse to overwrite staged data: '
                f'{eval_input_path}'
            )
        artifact_root.mkdir(parents=True, exist_ok=True)
        _ensure_vlm_stage_images_link(
            stage_images_path=artifact_root / 'images',
            source_images_dir=resolved_source_images_dir,
        )
        eval_input_path.write_text(
            '\n'.join(json.dumps(row, ensure_ascii=False) for row in stage_rows) + '\n',
            encoding='utf-8',
        )
        prepared_stages.append(
            {
                'stage_id': stage_spec.stage_id,
                'title': stage_spec.title,
                'included_titles': list(included_titles),
                'eval_input_path': str(eval_input_path),
                'image_link_path': str(artifact_root / 'images'),
                'sample_count': len(stage_rows),
                'category_counts': {
                    title: len(rows_by_title[title])
                    for title in included_titles
                },
            }
        )
    return {
        'suite_id': 'vlm',
        'source_data_path': str(source_data_path),
        'source_images_dir': str(resolved_source_images_dir),
        'prepared_stages': prepared_stages,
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
            eval_input_path=output_root / stage.stage_id / 'data.jsonl',
            eval_output_path=(output_root / stage.stage_id / 'eval_output.jsonl'),
            eval_log_path=(output_root / stage.stage_id / 'generation.log'),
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
        artifact_root = Path(str(stage['artifact_root']))
        eval_input_path = Path(str(stage['eval_input_path']))
        eval_output_path = Path(str(stage['eval_output_path']))
        eval_log_path = Path(str(stage['eval_log_path']))
        stage_payload_path = Path(str(stage['stage_payload_path']))
        stage_images_path = artifact_root / 'images'
        eval_input_row_count = (
            _count_jsonl_rows(eval_input_path)
            if eval_input_path.is_file()
            else None
        )
        stage_summaries.append(
            {
                'stage_id': stage_id,
                'artifact_root': str(artifact_root),
                'eval_script_path': str(eval_script_path),
                'eval_script_exists': eval_script_path.is_file(),
                'eval_input_exists': eval_input_path.is_file(),
                'eval_input_row_count': eval_input_row_count,
                'stage_images_path': str(stage_images_path),
                'stage_images_ready': stage_images_path.is_dir(),
                'eval_output_exists': eval_output_path.is_file(),
                'eval_log_exists': eval_log_path.is_file(),
                'stage_payload_exists': stage_payload_path.exists(),
                'runnable': (
                    eval_script_path.is_file()
                    and eval_input_path.is_file()
                    and stage_images_path.is_dir()
                    and not eval_output_path.exists()
                    and not eval_log_path.exists()
                    and not stage_payload_path.exists()
                ),
                'materializable': eval_output_path.is_file(),
            }
        )
    return {
        'suite_id': str(manifest['suite_id']),
        'output_root': str(manifest['output_root']),
        'stage_order': stage_order,
        'stages': stage_summaries,
        'runnable': all(
            bool(stage_summary['runnable'])
            for stage_summary in stage_summaries
        ),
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


def run_vlm_suite_external_eval_stage(
    manifest: dict[str, object],
    *,
    stage_id: str,
    model_path: str,
    api_key: str = '',
    judge_api_key: str = '',
    base_url: str = '',
    judge_base_url: str = '',
    user_prompt: str = '',
    judge_model_name: str = '',
) -> dict[str, object]:
    stage = _resolve_lane_stage(manifest, stage_id=stage_id)
    eval_root = Path(str(manifest['eval_root']))
    eval_script_path = Path(str(stage['eval_script_path']))
    eval_input_path = Path(str(stage['eval_input_path']))
    eval_output_path = Path(str(stage['eval_output_path']))
    eval_log_path = Path(str(stage['eval_log_path']))
    stage_payload_path = Path(str(stage['stage_payload_path']))
    stage_images_path = Path(str(stage['artifact_root'])) / 'images'

    if not eval_script_path.is_file():
        raise FileNotFoundError(
            f'missing eval script for stage_id={stage_id!r}: {eval_script_path}'
        )
    if not eval_root.is_dir():
        raise FileNotFoundError(f'missing eval root: {eval_root}')
    if not eval_input_path.is_file():
        raise FileNotFoundError(
            f'missing staged input file for stage_id={stage_id!r}: {eval_input_path}'
        )
    if not stage_images_path.is_dir():
        raise FileNotFoundError(
            f'missing staged images dir for stage_id={stage_id!r}: {stage_images_path}'
        )
    if eval_output_path.exists():
        raise FileExistsError(
            f'eval_output_path already exists for stage_id={stage_id!r}: {eval_output_path}'
        )
    if eval_log_path.exists():
        raise FileExistsError(
            f'eval_log_path already exists for stage_id={stage_id!r}: {eval_log_path}'
        )
    if stage_payload_path.exists():
        raise FileExistsError(
            f'stage_payload_path already exists for stage_id={stage_id!r}: {stage_payload_path}'
        )

    eval_output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(eval_script_path),
        '--input_file', str(eval_input_path),
        '--output_file', str(eval_output_path),
        '--model_path', model_path,
    ]
    if api_key:
        command.extend(['--api_key', api_key])
    if judge_api_key:
        command.extend(['--judge_api_key', judge_api_key])
    if base_url:
        command.extend(['--base_url', base_url])
    if judge_base_url:
        command.extend(['--judge_base_url', judge_base_url])
    if user_prompt:
        command.extend(['--user_prompt', user_prompt])
    if judge_model_name:
        command.extend(['--judge_model_name', judge_model_name])

    with eval_log_path.open('w', encoding='utf-8') as log_handle:
        subprocess.run(
            command,
            cwd=eval_root,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=True,
        )

    return {
        'stage_id': stage_id,
        'eval_root': str(eval_root),
        'eval_input_path': str(eval_input_path),
        'eval_output_path': str(eval_output_path),
        'eval_log_path': str(eval_log_path),
        'model_path': model_path,
        'command': command,
    }


def run_vlm_suite_external_eval_lane(
    manifest: dict[str, object],
    *,
    model_path: str,
    materialize_after: bool = True,
    api_key: str = '',
    judge_api_key: str = '',
    base_url: str = '',
    judge_base_url: str = '',
    user_prompt: str = '',
    judge_model_name: str = '',
) -> dict[str, object]:
    preflight = validate_vlm_suite_lane_manifest(manifest)
    blocked_stage_ids = [
        str(stage_summary['stage_id'])
        for stage_summary in list(preflight['stages'])
        if not bool(stage_summary['runnable'])
    ]
    if blocked_stage_ids:
        raise RuntimeError(
            'VLM suite lane is not runnable from a clean staged-input state; '
            f'blocked stages: {blocked_stage_ids}'
        )

    executed_stages = [
        run_vlm_suite_external_eval_stage(
            manifest,
            stage_id=stage_id,
            model_path=model_path,
            api_key=api_key,
            judge_api_key=judge_api_key,
            base_url=base_url,
            judge_base_url=judge_base_url,
            user_prompt=user_prompt,
            judge_model_name=judge_model_name,
        )
        for stage_id in list(manifest['stage_order'])
    ]
    materialize_result: dict[str, object] | None = None
    if materialize_after:
        materialize_result = materialize_vlm_suite_lane(manifest)
    return {
        'preflight': preflight,
        'executed_stages': executed_stages,
        'materialized': materialize_after,
        'family_result_path': str(manifest['family_result_path']),
        'family_summary_path': str(manifest['family_summary_path']),
        'materialize_result': materialize_result,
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


def _load_vlm_source_rows(source_data_path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for raw_line in source_data_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise TypeError(f'expected dict row in {source_data_path}, got {type(payload)!r}')
        required_fields = {'tag', 'image_path', 'question'}
        missing_fields = sorted(required_fields.difference(payload))
        if missing_fields:
            raise ValueError(
                f'VisuLogic source row is missing required fields {missing_fields}: {payload}'
            )
        answer_value = payload.get('answer', payload.get('label'))
        if answer_value is None:
            raise ValueError(
                'VisuLogic source row must contain either "answer" or official '
                f'"label" field: {payload}'
            )
        normalized_payload = dict(payload)
        normalized_payload['answer'] = str(answer_value)
        rows.append(normalized_payload)
    if not rows:
        raise ValueError(f'no source rows found in {source_data_path}')
    return rows


def _ensure_vlm_stage_images_link(
    *,
    stage_images_path: Path,
    source_images_dir: Path,
) -> None:
    if stage_images_path.is_symlink():
        if stage_images_path.resolve() != source_images_dir.resolve():
            raise FileExistsError(
                'stage images symlink points to a different source dir: '
                f'{stage_images_path} -> {stage_images_path.resolve()}'
            )
        return
    if stage_images_path.exists():
        if stage_images_path.resolve() != source_images_dir.resolve():
            raise FileExistsError(
                f'stage images path already exists and is not the expected dir: {stage_images_path}'
            )
        return
    stage_images_path.symlink_to(source_images_dir.resolve(), target_is_directory=True)


def _count_jsonl_rows(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
