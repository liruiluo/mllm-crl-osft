from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

BENCHMARK_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = BENCHMARK_ROOT.parent
CANONICAL_PROTOCOL_LEDGER_PATH = (
    BENCHMARK_ROOT
    / 'docs'
    / 'baselines'
    / 'canonical-protocol-ledger.md'
)
OSFT_ALGORITHMIC_CANONICAL_SCRIPT_NAME = (
    'crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh'
)
SCRIPT_BACKED_BASELINE_METHOD_IDS = frozenset(
    {
        'vanilla',
        'osft',
        'splitlora',
        'ewc',
        'redo',
        'fire',
        'muon',
        'prompt_replay',
    }
)
CANONICAL_BASELINE_TASK_CONFIG_NAME = 'crl_tasks_algorithmic.yaml'
CANONICAL_COMMON_CONFIG_FILES = (
    BENCHMARK_ROOT / 'conf' / 'common' / 'data' / 'canonical500.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'model' / 'qwen3_4b.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'actor' / 'grpo_fsdp.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'rollout' / 'vllm.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'ref' / 'default.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'algorithm' / 'grpo.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'trainer' / 'canonical500.yaml',
    BENCHMARK_ROOT / 'conf' / 'common' / 'fsdp' / 'offload.yaml',
)


def deep_merge_dict(
    base: dict[str, object],
    override: dict[str, object],
) -> dict[str, object]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = deep_merge_dict(existing, value)
            continue
        merged[key] = copy.deepcopy(value)
    return merged



def mapping_lookup(mapping: dict[str, Any], *path: str) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, dict) or key not in current:
            dotted_path = '.'.join(path)
            raise KeyError(f'missing canonical common config key: {dotted_path}')
        current = current[key]
    return current


@lru_cache(maxsize=1)
def _load_canonical_common_defaults_cached() -> dict[str, object]:
    merged: dict[str, object] = {}
    for config_path in CANONICAL_COMMON_CONFIG_FILES:
        payload = yaml.safe_load(config_path.read_text(encoding='utf-8')) or {}
        common_payload = payload.get('common', {})
        if not isinstance(common_payload, dict):
            raise TypeError(
                f'expected top-level common mapping in {config_path}'
            )
        merged = deep_merge_dict(merged, common_payload)
    return merged



def build_canonical_common_defaults() -> dict[str, object]:
    return copy.deepcopy(_load_canonical_common_defaults_cached())



def resolve_existing_reference_path(candidates: list[Path]) -> Path:
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        'missing canonical reference path; tried: '
        + ', '.join(str(path) for path in candidates)
    )



def build_osft_canonical_script_candidates() -> list[Path]:
    env_root = os.environ.get('MLLM_CRL_UPSTREAM_ROOT', '').strip()
    candidates = [
        WORKSPACE_ROOT
        / 'mllm-crl'
        / 'example_scripts'
        / 'reasoning_gym'
        / OSFT_ALGORITHMIC_CANONICAL_SCRIPT_NAME,
    ]
    if env_root:
        candidates.append(
            Path(env_root)
            / 'example_scripts'
            / 'reasoning_gym'
            / OSFT_ALGORITHMIC_CANONICAL_SCRIPT_NAME
        )
    deduped_candidates: list[Path] = []
    seen_paths: set[str] = set()
    for candidate in candidates:
        path_text = str(candidate)
        if path_text in seen_paths:
            continue
        deduped_candidates.append(candidate)
        seen_paths.add(path_text)
    return deduped_candidates



def resolve_osft_algorithmic_canonical_script_path() -> Path:
    return resolve_existing_reference_path(
        build_osft_canonical_script_candidates()
    )



def build_canonical_baseline_defaults() -> dict[str, object]:
    common = build_canonical_common_defaults()
    return {
        'model_path': mapping_lookup(common, 'model', 'path'),
        'task_config_name': CANONICAL_BASELINE_TASK_CONFIG_NAME,
        'algorithm': mapping_lookup(common, 'algorithm', 'adv_estimator'),
        'actor_strategy': mapping_lookup(common, 'actor', 'strategy'),
        'rollout_backend': mapping_lookup(common, 'rollout', 'name'),
        'max_prompt_length': mapping_lookup(
            common,
            'data',
            'max_prompt_length',
        ),
        'max_response_length': mapping_lookup(
            common,
            'data',
            'max_response_length',
        ),
        'train_batch_size': mapping_lookup(common, 'data', 'train_batch_size'),
        'filter_overlong_prompts': mapping_lookup(
            common,
            'data',
            'filter_overlong_prompts',
        ),
        'truncation': mapping_lookup(common, 'data', 'truncation'),
        'shuffle': mapping_lookup(common, 'data', 'shuffle'),
        'dataloader_num_workers': mapping_lookup(
            common,
            'data',
            'dataloader_num_workers',
        ),
        'steps_per_task': mapping_lookup(common, 'data', 'steps_per_task'),
        'total_training_steps': mapping_lookup(
            common,
            'trainer',
            'total_training_steps',
        ),
        'total_epochs': mapping_lookup(common, 'trainer', 'total_epochs'),
        'save_freq': mapping_lookup(common, 'trainer', 'save_freq'),
        'test_freq': mapping_lookup(common, 'trainer', 'test_freq'),
        'rollout_gpu_memory_utilization': mapping_lookup(
            common,
            'rollout',
            'gpu_memory_utilization',
        ),
        'rollout_n': mapping_lookup(common, 'rollout', 'n'),
        'ppo_mini_batch_size': mapping_lookup(
            common,
            'actor',
            'ppo_mini_batch_size',
        ),
        'ppo_micro_batch_size_per_gpu': mapping_lookup(
            common,
            'actor',
            'ppo_micro_batch_size_per_gpu',
        ),
        'rollout_log_prob_micro_batch_size_per_gpu': mapping_lookup(
            common,
            'rollout',
            'log_prob_micro_batch_size_per_gpu',
        ),
        'ref_log_prob_micro_batch_size_per_gpu': mapping_lookup(
            common,
            'ref',
            'log_prob_micro_batch_size_per_gpu',
        ),
        'actor_lr': mapping_lookup(common, 'actor', 'optim', 'lr'),
        'actor_model_use_shm': mapping_lookup(common, 'model', 'use_shm'),
        'actor_use_torch_compile': mapping_lookup(
            common,
            'actor',
            'use_torch_compile',
        ),
        'ref_use_torch_compile': mapping_lookup(
            common,
            'ref',
            'use_torch_compile',
        ),
        'actor_use_kl_loss': mapping_lookup(common, 'actor', 'use_kl_loss'),
        'actor_kl_loss_coef': mapping_lookup(
            common,
            'actor',
            'kl_loss_coef',
        ),
        'actor_kl_loss_type': mapping_lookup(
            common,
            'actor',
            'kl_loss_type',
        ),
        'actor_entropy_coeff': mapping_lookup(
            common,
            'actor',
            'entropy_coeff',
        ),
        'actor_entropy_from_logits_with_chunking': mapping_lookup(
            common,
            'actor',
            'entropy_from_logits_with_chunking',
        ),
        'ref_entropy_from_logits_with_chunking': mapping_lookup(
            common,
            'ref',
            'entropy_from_logits_with_chunking',
        ),
        'rollout_load_format': mapping_lookup(common, 'rollout', 'load_format'),
        'rollout_tensor_model_parallel_size': mapping_lookup(
            common,
            'rollout',
            'tensor_model_parallel_size',
        ),
        'trainer_val_before_train': mapping_lookup(
            common,
            'trainer',
            'val_before_train',
        ),
        'actor_param_offload': mapping_lookup(
            common,
            'fsdp',
            'actor',
            'param_offload',
        ),
        'actor_optimizer_offload': mapping_lookup(
            common,
            'fsdp',
            'actor',
            'optimizer_offload',
        ),
        'actor_forward_prefetch': mapping_lookup(
            common,
            'fsdp',
            'actor',
            'forward_prefetch',
        ),
        'ref_param_offload': mapping_lookup(
            common,
            'fsdp',
            'ref',
            'param_offload',
        ),
        'ref_forward_prefetch': mapping_lookup(
            common,
            'fsdp',
            'ref',
            'forward_prefetch',
        ),
    }



def build_canonical_baseline_runtime_defaults() -> dict[str, object]:
    common = build_canonical_common_defaults()
    return {
        'gpu_count': mapping_lookup(common, 'trainer', 'n_gpus_per_node'),
        'cpu_count': mapping_lookup(common, 'trainer', 'ray_num_cpus'),
    }


@dataclass(frozen=True)
class StageIncrementalProtocol:
    task_stream_name: str
    stage_count: int
    measures_current_task_score: bool = True
    measures_acc: bool = True
    measures_bwt: bool = True
    measures_fwt: bool = True
    measures_base_forgetting: bool = True
    measures_cost: bool = True


@dataclass(frozen=True)
class CanonicalProtocolReference:
    method_id: str
    reference_kind: str
    reference_name: str
    scope: str = 'benchmark-native'
    frozen: bool = False
    reference_path: str | None = None
    ledger_path: str | None = None
    defaults: dict[str, object] = field(default_factory=dict)
    note: str = ''

    def manifest(self) -> dict[str, object]:
        return {
            'method_id': self.method_id,
            'reference_kind': self.reference_kind,
            'reference_name': self.reference_name,
            'scope': self.scope,
            'frozen': self.frozen,
            'reference_path': self.reference_path,
            'ledger_path': self.ledger_path,
            'defaults': dict(self.defaults),
            'note': self.note,
        }



def build_canonical_protocol_reference(
    method_id: str,
) -> dict[str, object] | None:
    if method_id in SCRIPT_BACKED_BASELINE_METHOD_IDS:
        canonical_script_path = (
            resolve_osft_algorithmic_canonical_script_path()
        )
        return CanonicalProtocolReference(
            method_id=method_id,
            reference_kind='script-backed-baseline',
            reference_name=canonical_script_path.name,
            scope='benchmark-native',
            frozen=True,
            reference_path=str(canonical_script_path),
            ledger_path=str(CANONICAL_PROTOCOL_LEDGER_PATH),
            defaults=build_canonical_baseline_defaults(),
            note=(
                'Script-backed no-algorithm baseline. All benchmark methods '
                'must inherit this 500-step reasoning_gym configuration and '
                'layer only method-specific overrides on top; current live '
                'lane settings may differ and must not silently replace this '
                'reference. Hardware card/CPU counts are runtime context and '
                'are intentionally excluded from these canonical defaults.'
            ),
        ).manifest()

    return CanonicalProtocolReference(
        method_id=method_id,
        reference_kind='unfrozen-benchmark-owned',
        reference_name=method_id,
        scope='benchmark-native',
        frozen=False,
        ledger_path=str(CANONICAL_PROTOCOL_LEDGER_PATH),
        note=(
            'No separate script-backed canonical protocol is frozen for this '
            'baseline yet; do not infer canonical protocol from temporary '
            'live-lane settings.'
        ),
    ).manifest()
