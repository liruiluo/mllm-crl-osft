from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from continual_reasoning_gym.base_ability.summary import (
    average_base_ability_score,
)
from continual_reasoning_gym.base_ability.suites import ordered_score_vector
from continual_reasoning_gym.external_backends.lm_eval_harness import (
    load_lm_eval_suite_scores,
)
from continual_reasoning_gym.integration.runtime_paths import remap_path_into_repo

if TYPE_CHECKING:
    from collections.abc import Mapping


def parse_hydra_override_value(
    overrides: list[str] | tuple[str, ...],
    key: str,
) -> str | None:
    prefix = f'{key}='
    for override in overrides:
        if override.startswith(prefix):
            return override[len(prefix) :]
    return None


@dataclass(frozen=True)
class ExternalCheckpointSpec:
    label: str
    checkpoint_dir: str | None
    global_step: int | None
    checkpoint_format: str
    export_required: bool
    model_path_hint: str | None = None
    export_output_dir: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            'label': self.label,
            'checkpoint_dir': self.checkpoint_dir,
            'global_step': self.global_step,
            'checkpoint_format': self.checkpoint_format,
            'export_required': self.export_required,
            'model_path_hint': self.model_path_hint,
            'export_output_dir': self.export_output_dir,
        }


@dataclass(frozen=True)
class ExternalBaseAbilityRunSpec:
    method_id: str
    experiment_name: str
    probe_set: str
    source_family: str
    suite_ids: list[str]
    repo_root: Path
    run_root: Path
    exp_dir: Path
    model_path: str | None
    checkpoints: list[ExternalCheckpointSpec]
    template_input_path: Path
    merged_input_path: Path

    def as_dict(self) -> dict[str, object]:
        return {
            'method_id': self.method_id,
            'experiment_name': self.experiment_name,
            'probe_set': self.probe_set,
            'source_family': self.source_family,
            'suite_ids': self.suite_ids,
            'repo_root': str(self.repo_root),
            'run_root': str(self.run_root),
            'exp_dir': str(self.exp_dir),
            'model_path': self.model_path,
            'checkpoints': [
                checkpoint.as_dict() for checkpoint in self.checkpoints
            ],
            'template_input_path': str(self.template_input_path),
            'merged_input_path': str(self.merged_input_path),
        }


def checkpoint_label_sort_key(label: str) -> tuple[int, int, str]:
    if label == 'baseline':
        return (0, -1, label)
    match = re.fullmatch(r'global_step_(\d+)', label)
    if match is not None:
        return (1, int(match.group(1)), label)
    return (2, 0, label)


def canonicalize_checkpoint_scores(
    checkpoint_scores: Mapping[str, Mapping[str, float]],
) -> list[tuple[str, Mapping[str, float]]]:
    return sorted(
        checkpoint_scores.items(),
        key=lambda item: checkpoint_label_sort_key(str(item[0])),
    )


def list_checkpoint_dirs(exp_dir: Path) -> list[tuple[int, Path]]:
    checkpoint_candidates: list[tuple[int, Path]] = []
    for checkpoint_dir in exp_dir.glob('global_step_*'):
        if not checkpoint_dir.is_dir():
            continue
        try:
            global_step = int(checkpoint_dir.name.split('global_step_')[-1])
        except ValueError:
            continue
        checkpoint_candidates.append((global_step, checkpoint_dir))
    return sorted(checkpoint_candidates, key=lambda item: item[0])


LOADABLE_HF_WEIGHT_FILES = (
    'model.safetensors',
    'model.safetensors.index.json',
    'pytorch_model.bin',
    'pytorch_model.bin.index.json',
)


def is_loadable_hf_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if not (path / 'config.json').is_file():
        return False
    return any(
        (path / filename).is_file()
        for filename in LOADABLE_HF_WEIGHT_FILES
    )


def resolve_external_checkpoint_root(exp_dir: Path, *, run_root: Path) -> Path:
    checkpoint_root = exp_dir.resolve()
    if list_checkpoint_dirs(checkpoint_root):
        return checkpoint_root

    fallback_root = (run_root / 'checkpoints').resolve()
    if (
        fallback_root != checkpoint_root
        and list_checkpoint_dirs(fallback_root)
    ):
        print(
            '[external_base_ability_eval] falling back to checkpoint root: '
            f'{fallback_root} (requested exp_dir={checkpoint_root})',
            file=sys.stderr,
            flush=True,
        )
        return fallback_root

    return checkpoint_root


def list_checkpoint_entries(exp_dir: Path) -> list[ExternalCheckpointSpec]:
    entries = [
        ExternalCheckpointSpec(
            'baseline',
            None,
            None,
            checkpoint_format='base_model_reference',
            export_required=False,
        )
    ]
    for global_step, checkpoint_dir in list_checkpoint_dirs(exp_dir):
        hf_merged_candidates = (
            checkpoint_dir / 'huggingface_osft_merged',
            checkpoint_dir / 'actor' / 'huggingface_osft_merged',
        )
        actor_hf_dir = checkpoint_dir / 'actor' / 'huggingface'
        actor_dir = checkpoint_dir / 'actor'
        hf_merged_dir = next(
            (
                candidate
                for candidate in hf_merged_candidates
                if is_loadable_hf_model_dir(candidate)
            ),
            None,
        )
        if hf_merged_dir is not None:
            entries.append(
                ExternalCheckpointSpec(
                    label=checkpoint_dir.name,
                    checkpoint_dir=str(hf_merged_dir),
                    global_step=global_step,
                    checkpoint_format='hf_merged',
                    export_required=False,
                    model_path_hint=str(hf_merged_dir),
                )
            )
            continue
        if is_loadable_hf_model_dir(actor_hf_dir):
            entries.append(
                ExternalCheckpointSpec(
                    label=checkpoint_dir.name,
                    checkpoint_dir=str(actor_hf_dir),
                    global_step=global_step,
                    checkpoint_format='actor_huggingface',
                    export_required=False,
                    model_path_hint=str(actor_hf_dir),
                )
            )
            continue
        if actor_dir.is_dir():
            entries.append(
                ExternalCheckpointSpec(
                    label=checkpoint_dir.name,
                    checkpoint_dir=str(actor_dir),
                    global_step=global_step,
                    checkpoint_format='fsdp_sharded_actor',
                    export_required=True,
                )
            )
            continue
        entries.append(
            ExternalCheckpointSpec(
                label=checkpoint_dir.name,
                checkpoint_dir=str(checkpoint_dir),
                global_step=global_step,
                checkpoint_format='checkpoint_dir',
                export_required=True,
            )
        )
    return entries


def build_external_base_ability_run_spec(
    *,
    launch_manifest: Mapping[str, object],
    eval_manifest: Mapping[str, object],
    base_ability_override: Mapping[str, object] | None = None,
) -> ExternalBaseAbilityRunSpec:
    base_ability = _resolve_base_ability_config(
        eval_manifest=eval_manifest,
        base_ability_override=base_ability_override,
    )
    if not bool(base_ability.get('enabled', False)):
        raise ValueError('base_ability is disabled in eval manifest')

    repo_runtime_root = Path(__file__).resolve().parents[2]
    repo_root = remap_path_into_repo(
        Path(str(eval_manifest['repo_root'])),
        repo_root=repo_runtime_root,
    ).resolve()
    run_root = remap_path_into_repo(
        Path(str(eval_manifest['run_root'])),
        repo_root=repo_root,
    ).resolve(strict=False)
    exp_dir = resolve_external_checkpoint_root(
        remap_path_into_repo(
            Path(str(eval_manifest['exp_dir'])),
            repo_root=repo_root,
        ),
        run_root=run_root,
    )
    template_input_path = resolve_optional_manifest_path(
        eval_manifest,
        key='base_ability_template_path',
        default=run_root / 'eval' / 'external_base_ability.template.json',
        repo_root=repo_root,
    )
    merged_input_path = resolve_optional_manifest_path(
        eval_manifest,
        key='base_ability_input_path',
        default=run_root / 'eval' / 'external_base_ability.json',
        repo_root=repo_root,
    )

    hydra_overrides = list(launch_manifest.get('hydra_overrides', []))
    model_path = parse_hydra_override_value(
        hydra_overrides,
        'actor_rollout_ref.model.path',
    )

    return ExternalBaseAbilityRunSpec(
        method_id=str(eval_manifest['method_id']),
        experiment_name=str(eval_manifest['experiment_name']),
        probe_set=str(base_ability.get('probe_set', 'custom')),
        source_family=str(
            base_ability.get('source_family', 'external_generic')
        ),
        suite_ids=[str(item) for item in base_ability.get('suite_ids', [])],
        repo_root=repo_root,
        run_root=run_root,
        exp_dir=exp_dir,
        model_path=model_path,
        checkpoints=_attach_export_targets(
            list_checkpoint_entries(exp_dir),
            run_root=run_root,
            model_path=model_path,
        ),
        template_input_path=template_input_path,
        merged_input_path=merged_input_path,
    )


def _resolve_base_ability_config(
    *,
    eval_manifest: Mapping[str, object],
    base_ability_override: Mapping[str, object] | None,
) -> Mapping[str, object]:
    if base_ability_override is not None:
        return base_ability_override
    base_ability = eval_manifest.get('base_ability')
    if not isinstance(base_ability, dict):
        raise ValueError('eval manifest does not carry base_ability config')
    return base_ability


def resolve_optional_manifest_path(
    manifest: Mapping[str, object],
    *,
    key: str,
    default: Path,
    repo_root: Path,
) -> Path:
    value = manifest.get(key)
    if value in (None, ''):
        return default.resolve()
    return remap_path_into_repo(
        Path(str(value)),
        repo_root=repo_root,
    ).resolve(strict=False)


def write_external_base_ability_run_spec(
    spec: ExternalBaseAbilityRunSpec,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(spec.as_dict(), ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _attach_export_targets(
    checkpoints: list[ExternalCheckpointSpec],
    *,
    run_root: Path,
    model_path: str | None,
) -> list[ExternalCheckpointSpec]:
    export_root = run_root / 'eval' / 'external_models'
    attached: list[ExternalCheckpointSpec] = []
    for checkpoint in checkpoints:
        if checkpoint.label == 'baseline':
            attached.append(
                ExternalCheckpointSpec(
                    label=checkpoint.label,
                    checkpoint_dir=checkpoint.checkpoint_dir,
                    global_step=checkpoint.global_step,
                    checkpoint_format=checkpoint.checkpoint_format,
                    export_required=False,
                    model_path_hint=model_path,
                    export_output_dir=None,
                )
            )
            continue
        attached.append(
            ExternalCheckpointSpec(
                label=checkpoint.label,
                checkpoint_dir=checkpoint.checkpoint_dir,
                global_step=checkpoint.global_step,
                checkpoint_format=checkpoint.checkpoint_format,
                export_required=checkpoint.export_required,
                model_path_hint=checkpoint.model_path_hint,
                export_output_dir=(
                    None
                    if not checkpoint.export_required
                    else str(export_root / checkpoint.label)
                ),
            )
        )
    return attached


def build_external_base_ability_payload(
    *,
    source_family: str,
    probe_set: str,
    suite_ids: list[str] | tuple[str, ...],
    checkpoint_scores: Mapping[str, Mapping[str, float]],
    final_checkpoint_label: str | None = None,
    baseline_label: str = 'baseline',
) -> dict[str, object]:
    if baseline_label not in checkpoint_scores:
        raise ValueError(
            f'missing baseline checkpoint scores: {baseline_label!r}'
        )
    ordered_suite_ids = list(suite_ids)
    canonical_checkpoint_scores: dict[str, dict[str, float]] = {}
    for label, score_map in canonicalize_checkpoint_scores(checkpoint_scores):
        resolved_suite_ids, scores = ordered_score_vector(
            score_map,
            suite_ids=ordered_suite_ids,
        )
        if resolved_suite_ids != ordered_suite_ids:
            raise ValueError(
                'suite order drift detected while building payload'
            )
        canonical_checkpoint_scores[str(label)] = {
            suite_id: float(score)
            for suite_id, score in zip(ordered_suite_ids, scores, strict=True)
        }

    checkpoint_labels = list(canonical_checkpoint_scores.keys())
    if final_checkpoint_label is None:
        final_checkpoint_label = checkpoint_labels[-1]
    if final_checkpoint_label not in canonical_checkpoint_scores:
        raise ValueError(
            f'unknown final checkpoint label: {final_checkpoint_label!r}'
        )

    baseline_scores = [
        canonical_checkpoint_scores[baseline_label][suite_id]
        for suite_id in ordered_suite_ids
    ]
    final_scores = [
        canonical_checkpoint_scores[final_checkpoint_label][suite_id]
        for suite_id in ordered_suite_ids
    ]
    forgetting = (
        average_base_ability_score(baseline_scores)
        - average_base_ability_score(final_scores)
    )
    return {
        'source_family': str(source_family),
        'probe_set': str(probe_set),
        'suite_ids': ordered_suite_ids,
        'task_names': ordered_suite_ids,
        'checkpoint_labels': checkpoint_labels,
        'checkpoint_scores': canonical_checkpoint_scores,
        'scores': final_scores,
        'stage0_scores': baseline_scores,
        'forgetting': forgetting,
    }


def collect_lm_eval_harness_checkpoint_scores(
    spec: ExternalBaseAbilityRunSpec,
    *,
    results_root: Path | None = None,
) -> dict[str, dict[str, float]]:
    effective_results_root = (
        results_root
        if results_root is not None
        else spec.run_root / 'eval' / 'external_runs' / 'lm_eval_harness'
    )
    checkpoint_scores: dict[str, dict[str, float]] = {}
    for checkpoint in spec.checkpoints:
        checkpoint_scores[checkpoint.label] = load_lm_eval_suite_scores(
            effective_results_root / checkpoint.label,
            suite_ids=spec.suite_ids,
        )
    return checkpoint_scores


def materialize_external_base_ability_from_lm_eval_harness(
    spec: ExternalBaseAbilityRunSpec,
    *,
    results_root: Path | None = None,
    checkpoint_scores_output_path: Path | None = None,
    output_path: Path | None = None,
    final_checkpoint_label: str | None = None,
) -> dict[str, object]:
    checkpoint_scores = collect_lm_eval_harness_checkpoint_scores(
        spec,
        results_root=results_root,
    )
    if checkpoint_scores_output_path is not None:
        checkpoint_scores_output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        checkpoint_scores_output_path.write_text(
            json.dumps(
                {
                    'source_family': spec.source_family,
                    'probe_set': spec.probe_set,
                    'suite_ids': spec.suite_ids,
                    'checkpoint_scores': checkpoint_scores,
                },
                ensure_ascii=False,
                indent=2,
            )
            + '\n',
            encoding='utf-8',
        )
    payload = build_external_base_ability_payload(
        source_family=spec.source_family,
        probe_set=spec.probe_set,
        suite_ids=spec.suite_ids,
        checkpoint_scores=checkpoint_scores,
        final_checkpoint_label=final_checkpoint_label,
    )
    effective_output_path = output_path or spec.merged_input_path
    effective_output_path.parent.mkdir(parents=True, exist_ok=True)
    effective_output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return payload
