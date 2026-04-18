from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess

from continual_reasoning_gym.integration.agent_suite_bridge import (
    build_agent_stage_end_eval_payload_from_artifacts,
    build_agent_suite_stage_specs,
    write_agent_family_result_outputs,
)


@dataclass(frozen=True)
class AgentSuiteLaneStage:
    stage_id: str
    title: str
    external_task_name: str
    train_script_path: Path
    eval_script_path: Path
    external_eval_workdir: Path
    upstream_rollout_log_dir: Path
    artifact_root: Path
    eval_log_path: Path
    rollout_log_dir: Path
    stage_payload_path: Path
    current_stage_metric: str
    workflow_quality_metric: str

    def as_dict(self) -> dict[str, object]:
        return {
            'stage_id': self.stage_id,
            'title': self.title,
            'external_task_name': self.external_task_name,
            'train_script_path': str(self.train_script_path),
            'eval_script_path': str(self.eval_script_path),
            'external_eval_workdir': str(self.external_eval_workdir),
            'upstream_rollout_log_dir': str(self.upstream_rollout_log_dir),
            'artifact_root': str(self.artifact_root),
            'eval_log_path': str(self.eval_log_path),
            'rollout_log_dir': str(self.rollout_log_dir),
            'stage_payload_path': str(self.stage_payload_path),
            'current_stage_metric': self.current_stage_metric,
            'workflow_quality_metric': self.workflow_quality_metric,
            'eval_log_capture_hint': (
                f'bash {self.eval_script_path} > {self.eval_log_path} 2>&1'
            ),
        }


def build_agent_suite_lane_manifest(
    *,
    agent_root: Path,
    output_root: Path,
) -> dict[str, object]:
    agent_root = agent_root.resolve()
    output_root = output_root.resolve()
    stage_payload_root = output_root / 'stage_payloads'
    stage_specs = build_agent_suite_stage_specs()
    stages: list[AgentSuiteLaneStage] = []
    for stage in stage_specs:
        if len(stage.external_task_names) != 1:
            raise ValueError(
                'agent suite first-wave stages must map to exactly one '
                f'external task name, got {stage.external_task_names!r}'
            )
        task_name = stage.external_task_names[0]
        train_script_path = (
            agent_root
            / 'examples'
            / 'train'
            / 'AgentGym-RL'
            / f'{task_name}_train.sh'
        )
        eval_script_path = (
            agent_root / 'examples' / 'eval' / f'{task_name}_eval.sh'
        )
        if not train_script_path.is_file():
            raise FileNotFoundError(
                f'missing agent train script for {stage.stage_id}: '
                f'{train_script_path}'
            )
        if not eval_script_path.is_file():
            raise FileNotFoundError(
                f'missing agent eval script for {stage.stage_id}: '
                f'{eval_script_path}'
            )
        artifact_root = output_root / stage.stage_id
        stages.append(
            AgentSuiteLaneStage(
                stage_id=stage.stage_id,
                title=stage.title,
                external_task_name=task_name,
                train_script_path=train_script_path,
                eval_script_path=eval_script_path,
                external_eval_workdir=agent_root,
                upstream_rollout_log_dir=(
                    agent_root / 'AgentGym-RL' / 'scripts' / 'executer_logs'
                ),
                artifact_root=artifact_root,
                eval_log_path=artifact_root / 'generation.log',
                rollout_log_dir=artifact_root / 'executer_logs',
                stage_payload_path=stage_payload_root / f'{stage.stage_id}.json',
                current_stage_metric='pass_at_n',
                workflow_quality_metric='avg_at_n',
            )
        )

    family_result_path = output_root / 'family' / 'benchmark_result.json'
    family_summary_path = output_root / 'family' / 'benchmark_summary.json'
    manifest = {
        'suite_id': 'agent',
        'source_format': 'agent_suite_lane_manifest_v1',
        'agent_root': str(agent_root),
        'output_root': str(output_root),
        'stage_order': [stage.stage_id for stage in stages],
        'stages': [stage.as_dict() for stage in stages],
        'family_result_path': str(family_result_path),
        'family_summary_path': str(family_summary_path),
    }
    return manifest


def write_agent_suite_lane_manifest(
    manifest: dict[str, object],
    output_path: Path,
) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return manifest


def validate_agent_suite_lane_manifest(
    manifest: dict[str, object],
) -> dict[str, object]:
    if manifest.get('source_format') != 'agent_suite_lane_manifest_v1':
        raise ValueError(
            'expected agent_suite_lane_manifest_v1, got '
            f'{manifest.get("source_format")!r}'
        )
    expected_stage_order = [
        stage.stage_id
        for stage in build_agent_suite_stage_specs()
    ]
    stage_order = [str(stage_id) for stage_id in list(manifest['stage_order'])]
    if stage_order != expected_stage_order:
        raise ValueError(
            'agent suite lane manifest stage_order drifted from the '
            'benchmark-owned first-wave order: '
            f'expected {expected_stage_order!r}, got {stage_order!r}'
        )
    stages = list(manifest['stages'])
    if len(stages) != len(stage_order):
        raise ValueError(
            'manifest stage count does not match stage_order: '
            f'{len(stages)} vs {len(stage_order)}'
        )

    stage_summaries: list[dict[str, object]] = []
    for stage_id in stage_order:
        stage = _resolve_lane_stage(manifest, stage_id=stage_id)
        train_script_path = Path(str(stage['train_script_path']))
        eval_script_path = Path(str(stage['eval_script_path']))
        external_eval_workdir = Path(str(stage['external_eval_workdir']))
        upstream_rollout_log_dir = Path(str(stage['upstream_rollout_log_dir']))
        eval_log_path = Path(str(stage['eval_log_path']))
        rollout_log_dir = Path(str(stage['rollout_log_dir']))
        stage_payload_path = Path(str(stage['stage_payload_path']))
        if not train_script_path.is_file():
            raise FileNotFoundError(
                f'missing train script for stage_id={stage_id!r}: '
                f'{train_script_path}'
            )
        if not eval_script_path.is_file():
            raise FileNotFoundError(
                f'missing eval script for stage_id={stage_id!r}: '
                f'{eval_script_path}'
            )
        if not external_eval_workdir.is_dir():
            raise FileNotFoundError(
                f'missing external eval workdir for stage_id={stage_id!r}: '
                f'{external_eval_workdir}'
            )
        eval_log_exists = eval_log_path.exists()
        rollout_log_exists = rollout_log_dir.exists()
        upstream_rollout_exists = upstream_rollout_log_dir.exists()
        stage_summaries.append(
            {
                'stage_id': stage_id,
                'artifact_root': str(Path(str(stage['artifact_root']))),
                'train_script_path': str(train_script_path),
                'eval_script_path': str(eval_script_path),
                'external_eval_workdir': str(external_eval_workdir),
                'eval_log_exists': eval_log_exists,
                'rollout_log_exists': rollout_log_exists,
                'upstream_rollout_exists': upstream_rollout_exists,
                'stage_payload_exists': stage_payload_path.exists(),
                'runnable': (
                    not eval_log_exists
                    and not rollout_log_exists
                    and not upstream_rollout_exists
                ),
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
    }


def materialize_agent_suite_lane(
    manifest: dict[str, object],
) -> dict[str, object]:
    if manifest.get('source_format') != 'agent_suite_lane_manifest_v1':
        raise ValueError(
            'expected agent_suite_lane_manifest_v1, got '
            f'{manifest.get("source_format")!r}'
        )
    stage_payloads: list[dict[str, object]] = []
    seen_task_scores: dict[str, float] = {}
    for stage in list(manifest['stages']):
        if not isinstance(stage, dict):
            raise TypeError(f'expected stage mapping, got {type(stage)!r}')
        stage_payload = build_agent_stage_end_eval_payload_from_artifacts(
            stage_id=str(stage['stage_id']),
            rollout_log_dir=Path(str(stage['rollout_log_dir'])),
            eval_log_path=Path(str(stage['eval_log_path'])),
            seen_task_scores=seen_task_scores,
            current_stage_metric=str(stage['current_stage_metric']),
            workflow_quality_metric=str(stage['workflow_quality_metric']),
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
                for task_name, score in dict(
                    stage_payload['seen_task_scores']
                ).items()
            }
        )
        stage_payloads.append(stage_payload)

    family_result = write_agent_family_result_outputs(
        stage_payloads,
        normalized_output_path=Path(str(manifest['family_result_path'])),
        summary_output_path=Path(str(manifest['family_summary_path'])),
    )
    return {
        'manifest': manifest,
        'stage_payloads': stage_payloads,
        'family_result': family_result,
    }


def run_agent_suite_external_eval_lane(
    manifest: dict[str, object],
    *,
    materialize_after: bool = True,
) -> dict[str, object]:
    preflight = validate_agent_suite_lane_manifest(manifest)
    blocked_stage_ids = [
        str(stage_summary['stage_id'])
        for stage_summary in list(preflight['stages'])
        if not bool(stage_summary['runnable'])
    ]
    if blocked_stage_ids:
        raise RuntimeError(
            'agent suite lane is not runnable from a clean artifact state; '
            f'blocked stages: {blocked_stage_ids}'
        )

    executed_stages = [
        run_agent_suite_external_eval_stage(manifest, stage_id=stage_id)
        for stage_id in list(manifest['stage_order'])
    ]
    materialize_result: dict[str, object] | None = None
    if materialize_after:
        materialize_result = materialize_agent_suite_lane(manifest)
    return {
        'preflight': preflight,
        'executed_stages': executed_stages,
        'materialized': materialize_after,
        'family_result_path': str(manifest['family_result_path']),
        'family_summary_path': str(manifest['family_summary_path']),
        'materialize_result': materialize_result,
    }


def run_agent_suite_external_eval_stage(
    manifest: dict[str, object],
    *,
    stage_id: str,
) -> dict[str, object]:
    stage = _resolve_lane_stage(manifest, stage_id=stage_id)
    eval_log_path = Path(str(stage['eval_log_path']))
    rollout_log_dir = Path(str(stage['rollout_log_dir']))
    upstream_rollout_log_dir = Path(str(stage['upstream_rollout_log_dir']))
    external_eval_workdir = Path(str(stage['external_eval_workdir']))
    eval_script_path = Path(str(stage['eval_script_path']))

    if eval_log_path.exists():
        raise FileExistsError(
            f'eval_log_path already exists for stage_id={stage_id!r}: '
            f'{eval_log_path}'
        )
    if rollout_log_dir.exists():
        raise FileExistsError(
            f'rollout_log_dir already exists for stage_id={stage_id!r}: '
            f'{rollout_log_dir}'
        )
    if upstream_rollout_log_dir.exists():
        raise FileExistsError(
            'upstream rollout log dir already exists before launch; '
            f'refusing to reuse stale artifacts: {upstream_rollout_log_dir}'
        )

    eval_log_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_log_path.open('w', encoding='utf-8') as log_file:
        result = subprocess.run(
            ['bash', str(eval_script_path)],
            cwd=external_eval_workdir,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f'agent eval script failed for stage_id={stage_id!r}; '
            f'see log: {eval_log_path}'
        )
    if not upstream_rollout_log_dir.is_dir():
        raise FileNotFoundError(
            'expected upstream rollout log dir after eval stage run, got '
            f'{upstream_rollout_log_dir}'
        )
    rollout_log_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(upstream_rollout_log_dir, rollout_log_dir)
    shutil.rmtree(upstream_rollout_log_dir)
    return {
        'stage_id': stage_id,
        'eval_log_path': str(eval_log_path),
        'rollout_log_dir': str(rollout_log_dir),
        'eval_script_path': str(eval_script_path),
        'external_eval_workdir': str(external_eval_workdir),
    }


def _resolve_lane_stage(
    manifest: dict[str, object],
    *,
    stage_id: str,
) -> dict[str, object]:
    if manifest.get('source_format') != 'agent_suite_lane_manifest_v1':
        raise ValueError(
            'expected agent_suite_lane_manifest_v1, got '
            f'{manifest.get("source_format")!r}'
        )
    for stage in list(manifest['stages']):
        if not isinstance(stage, dict):
            raise TypeError(f'expected stage mapping, got {type(stage)!r}')
        if stage.get('stage_id') == stage_id:
            return stage
    raise ValueError(f'unknown agent suite stage_id in manifest: {stage_id!r}')
