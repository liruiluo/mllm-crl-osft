from __future__ import annotations

import hashlib
import inspect
import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

from continual_reasoning_gym.data.datasets import prepare_datasets
from continual_reasoning_gym.evaluation.metrics import (
    average_accuracy,
    backward_transfer,
)
from continual_reasoning_gym.orchestration.launch import (
    current_workspace_experiment_artifacts_root,
)
from continual_reasoning_gym.core.methods import (
    load_eval_support_module,
    method_spec_map,
)
from continual_reasoning_gym.integration.runtime_context import (
    install_runtime_context,
    instantiate_runtime_runner,
    resolve_runtime_hooks,
)

METRIC_KEY_RE = re.compile(
    r'^(?P<section>val-(?:core|aux))/(?P<data_source>[^/]+)/'
    r'(?P<var_name>[^/]+)/(?P<metric_name>[^/]+)$'
)
TRAINING_GLOBAL_STEP_RE = re.compile(r'training/global_step:(\d+)')
ROLLOUT_GPU_UTIL_DEFAULT = 0.35
MIN_TRANSFER_ROWS = 2
SHARED_BASELINE_CACHE_VERSION = 1
RAY_RUNTIME_ENV_PASSTHROUGH_KEYS = (
    'PYTHONPATH',
    'LD_LIBRARY_PATH',
    'PATH',
    'ASCEND_HOME_PATH',
    'ASCEND_OPP_PATH',
    'ASCEND_AICPU_PATH',
    'ASCEND_TOOLKIT_HOME',
    'ASCEND_CUSTOM_OPP_PATH',
    'ATB_HOME_PATH',
    'TIKTOKEN_ENCODINGS_BASE',
    'TIKTOKEN_RS_CACHE_DIR',
    'CUDA_VISIBLE_DEVICES',
    'NPU_VISIBLE_DEVICES',
    'ASCEND_RT_VISIBLE_DEVICES',
)


def parse_visible_device_count(raw_value: str | None) -> int | None:
    if raw_value is None:
        return None
    stripped = raw_value.strip()
    if not stripped:
        return 0
    if stripped in {'-1', 'none', 'None'}:
        return 0
    return len([part for part in stripped.split(',') if part.strip()])


def detect_visible_accelerator_count() -> int | None:
    for env_name in (
        'CUDA_VISIBLE_DEVICES',
        'ASCEND_VISIBLE_DEVICES',
        'NPU_VISIBLE_DEVICES',
    ):
        count = parse_visible_device_count(os.environ.get(env_name))
        if count is not None:
            return count
    try:
        import torch  # noqa: PLC0415
    except ModuleNotFoundError:
        return None
    if torch.cuda.is_available():
        return int(torch.cuda.device_count())
    torch_npu = getattr(torch, 'npu', None)
    if torch_npu is None:
        return None
    is_available = getattr(torch_npu, 'is_available', None)
    device_count = getattr(torch_npu, 'device_count', None)
    if callable(is_available) and is_available() and callable(device_count):
        return int(device_count())
    return None


def merge_runtime_env_passthrough_env_vars(
    runtime_env_env_vars: dict[str, object] | None,
) -> dict[str, object]:
    merged = dict(runtime_env_env_vars or {})
    for env_key in RAY_RUNTIME_ENV_PASSTHROUGH_KEYS:
        env_value = os.environ.get(env_key)
        if env_value:
            merged[env_key] = env_value
    return merged


def resolve_shared_baseline_source_method_id(method_id: str) -> str:
    method_spec = method_spec_map()[method_id]
    if method_spec.eval_kind == 'checkpoint_cl_local':
        return 'vanilla'
    return method_id


def build_shared_baseline_cache_payload(
    task_config,
    *,
    task_name: str,
    metric: str,
) -> dict[str, object]:
    from omegaconf import OmegaConf  # noqa: PLC0415

    task_payload = OmegaConf.select(
        task_config,
        f'reasoning_gym.datasets.{task_name}',
    )
    if task_payload is None:
        raise ValueError(
            f'missing task payload for shared baseline: {task_name!r}'
        )
    return {
        'schema_version': SHARED_BASELINE_CACHE_VERSION,
        'task_name': task_name,
        'task_payload': OmegaConf.to_container(task_payload, resolve=True),
        'metric': metric,
        'model_path': str(
            OmegaConf.select(
                task_config,
                'actor_rollout_ref.model.path',
                default='',
            )
        ),
        'dataset_size': int(
            OmegaConf.select(
                task_config,
                'reasoning_gym.dataset_size',
                default=0,
            )
        ),
        'max_prompt_length': int(
            OmegaConf.select(
                task_config,
                'data.max_prompt_length',
                default=0,
            )
        ),
        'max_response_length': int(
            OmegaConf.select(
                task_config,
                'data.max_response_length',
                default=0,
            )
        ),
        'custom_reward_function': str(
            OmegaConf.select(
                task_config,
                'custom_reward_function.path',
                default='',
            )
        ),
        'trust_remote_code': bool(
            OmegaConf.select(
                task_config,
                'data.trust_remote_code',
                default=False,
            )
        ),
    }


def build_shared_baseline_cache_key(
    task_config,
    *,
    task_name: str,
    metric: str,
) -> str:
    cache_payload = build_shared_baseline_cache_payload(
        task_config,
        task_name=task_name,
        metric=metric,
    )
    encoded = json.dumps(
        cache_payload,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def resolve_shared_baseline_cache_path(
    *,
    benchmark_root: Path,
    task_config,
    task_name: str,
    metric: str,
) -> Path:
    cache_key = build_shared_baseline_cache_key(
        task_config,
        task_name=task_name,
        metric=metric,
    )
    cache_root = (
        current_workspace_experiment_artifacts_root(benchmark_root)
        / 'shared-baselines'
    )
    return cache_root / f'{cache_key}.json'


def load_shared_baseline_score(
    *,
    benchmark_root: Path,
    task_config,
    task_name: str,
    metric: str,
) -> float | None:
    cache_path = resolve_shared_baseline_cache_path(
        benchmark_root=benchmark_root,
        task_config=task_config,
        task_name=task_name,
        metric=metric,
    )
    if not cache_path.is_file():
        return None
    payload = json.loads(cache_path.read_text(encoding='utf-8'))
    return float(payload['score'])


def write_shared_baseline_score(
    *,
    benchmark_root: Path,
    task_config,
    task_name: str,
    metric: str,
    score: float,
    source_method_id: str,
) -> Path:
    cache_path = resolve_shared_baseline_cache_path(
        benchmark_root=benchmark_root,
        task_config=task_config,
        task_name=task_name,
        metric=metric,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        **build_shared_baseline_cache_payload(
            task_config,
            task_name=task_name,
            metric=metric,
        ),
        'score': float(score),
        'source_method_id': source_method_id,
    }
    cache_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return cache_path


def build_shared_baseline_source_config(
    task_config,
    *,
    source_method_id: str,
):
    if source_method_id != 'vanilla':
        return task_config

    vanilla_eval_support = load_eval_support_module('vanilla')
    if (
        vanilla_eval_support is None
        or not hasattr(
            vanilla_eval_support,
            'build_shared_baseline_source_config',
        )
    ):
        raise RuntimeError(
            'vanilla eval support must define '
            'build_shared_baseline_source_config(...)'
        )
    return vanilla_eval_support.build_shared_baseline_source_config(
        task_config
    )


def compute_and_cache_shared_baseline_score(
    *,
    method_id: str,
    repo_root: Path,
    benchmark_root: Path,
    task_config,
    task_name: str,
    metric: str,
) -> float:
    cached_score = load_shared_baseline_score(
        benchmark_root=benchmark_root,
        task_config=task_config,
        task_name=task_name,
        metric=metric,
    )
    if cached_score is not None:
        print(
            '[checkpoint_eval] shared_baseline:cache_hit '
            f'task={task_name} metric={metric}',
            flush=True,
        )
        return cached_score

    source_method_id = resolve_shared_baseline_source_method_id(method_id)
    print(
        '[checkpoint_eval] shared_baseline:cache_miss '
        f'task={task_name} metric={metric} '
        f'source_method={source_method_id}',
        flush=True,
    )
    baseline_task_config = build_shared_baseline_source_config(
        task_config,
        source_method_id=source_method_id,
    )
    trainer = build_trainer(
        method_id=source_method_id,
        config=baseline_task_config,
        repo_root=repo_root,
        benchmark_root=benchmark_root,
    )
    try:
        baseline_metrics = validate_and_get_metrics(
            trainer,
            method_id=source_method_id,
            task_name=task_name,
            checkpoint_dir=None,
        )
        baseline_score = extract_primary_metric(
            baseline_metrics,
            metric=metric,
            data_source='reasoning_gym',
        )
    finally:
        import ray  # noqa: PLC0415

        ray.shutdown()

    write_shared_baseline_score(
        benchmark_root=benchmark_root,
        task_config=task_config,
        task_name=task_name,
        metric=metric,
        score=baseline_score,
        source_method_id=source_method_id,
    )
    return float(baseline_score)


def list_global_steps(exp_dir: Path) -> list[int]:
    steps: list[int] = []
    for path in exp_dir.glob('global_step_*'):
        if not path.is_dir():
            continue
        try:
            steps.append(int(path.name.split('global_step_')[-1]))
        except ValueError:
            continue
    return sorted(set(steps))


def select_target_steps(
    available_steps: list[int],
    target_steps: list[int],
    *,
    selection: str,
) -> list[int]:
    if not available_steps:
        raise ValueError('no checkpoint steps available for evaluation')

    selected_steps: list[int] = []
    for target_step in target_steps:
        if selection == 'exact':
            if target_step not in available_steps:
                raise ValueError(
                    f'missing exact checkpoint step {target_step}; '
                    f'available={available_steps}'
                )
            selected_steps.append(target_step)
            continue

        if selection == 'nearest':
            selected_steps.append(
                min(
                    available_steps,
                    key=lambda step: (abs(step - target_step), step),
                )
            )
            continue

        if selection == 'next':
            candidates = [
                step for step in available_steps if step >= target_step
            ]
            if not candidates:
                raise ValueError(
                    f'no checkpoint step >= {target_step}; '
                    f'available={available_steps}'
                )
            selected_steps.append(candidates[0])
            continue

        if selection == 'prev':
            candidates = [
                step for step in available_steps if step <= target_step
            ]
            if not candidates:
                raise ValueError(
                    f'no checkpoint step <= {target_step}; '
                    f'available={available_steps}'
                )
            selected_steps.append(candidates[-1])
            continue

        raise ValueError(f'unknown selection mode: {selection!r}')

    return selected_steps


def continual_learning_metrics(
    performance_matrix: list[list[float | None]],
    *,
    baseline: list[float] | None = None,
    single_task_final: list[float] | None = None,
) -> dict[str, float | None]:
    zero_shot_forward_transfer = None
    if baseline is not None and len(performance_matrix) >= MIN_TRANSFER_ROWS:
        deltas: list[float] = []
        for task_index in range(1, len(performance_matrix)):
            previous_row = performance_matrix[task_index - 1]
            previous_score = previous_row[task_index]
            baseline_score = baseline[task_index]
            if previous_score is None:
                continue
            deltas.append(float(previous_score) - float(baseline_score))
        if deltas:
            zero_shot_forward_transfer = float(sum(deltas) / len(deltas))

    learning_forward_transfer = None
    if single_task_final is not None:
        deltas = []
        for task_index, row in enumerate(performance_matrix):
            diagonal_score = row[task_index]
            single_task_score = single_task_final[task_index]
            if diagonal_score is None:
                continue
            deltas.append(float(diagonal_score) - float(single_task_score))
        if deltas:
            learning_forward_transfer = float(sum(deltas) / len(deltas))

    return {
        'avg_success_rate': average_accuracy(performance_matrix),
        'zero_shot_forward_transfer': zero_shot_forward_transfer,
        'learning_forward_transfer': learning_forward_transfer,
        'backward_transfer': backward_transfer(
            performance_matrix,
            aggregation='final',
        ),
    }


def build_eval_target_steps(
    task_names: list[str],
    *,
    full_task_order: list[str],
    steps_per_task: int,
) -> list[int]:
    task_to_index = {
        task_name: index
        for index, task_name in enumerate(full_task_order)
    }
    missing = [
        task_name for task_name in task_names if task_name not in task_to_index
    ]
    if missing:
        raise ValueError(
            f'unknown task names in evaluation subset: {missing}'
        )
    return [
        steps_per_task * (task_to_index[task_name] + 1)
        for task_name in task_names
    ]


def resolve_eval_task_names(
    full_task_order: list[str],
    *,
    tasks: list[str] | None,
    available_steps: list[int],
) -> list[str]:
    if tasks:
        task_names = [
            task_name for task_name in full_task_order if task_name in tasks
        ]
        missing_tasks = sorted(set(tasks) - set(task_names))
        if missing_tasks:
            raise ValueError(f'unknown tasks: {missing_tasks}')
        return task_names

    if available_steps and len(available_steps) < len(full_task_order):
        subset = full_task_order[: len(available_steps)]
        print(
            '[checkpoint_eval] auto-subsetting partial run: '
            f'{len(available_steps)} checkpoints available for '
            f'{len(full_task_order)} tasks; using first '
            f'{len(subset)} tasks: {subset}'
        )
        return subset

    return list(full_task_order)


def resolve_closure_task_names(
    full_task_order: list[str],
    *,
    tasks: list[str] | None,
    available_steps: list[int],
    steps_per_task: int,
) -> list[str]:
    if tasks:
        return resolve_eval_task_names(
            full_task_order,
            tasks=tasks,
            available_steps=available_steps,
        )

    if not available_steps:
        return list(full_task_order)

    exact_indices = [
        task_index
        for task_index, _task_name in enumerate(full_task_order)
        if steps_per_task * (task_index + 1) in available_steps
    ]
    if exact_indices:
        if len(exact_indices) < len(full_task_order):
            subset = [full_task_order[index] for index in exact_indices]
            print(
                '[checkpoint_eval] closure partial run: '
                f'diagonal checkpoints available for '
                f'{len(subset)}/{len(full_task_order)} tasks; '
                f'using tasks: {subset}'
            )
            return subset
        return list(full_task_order)

    inferred_indices = sorted({
        min(
            range(len(full_task_order)),
            key=lambda index: (
                abs(steps_per_task * (index + 1) - step),
                index,
            ),
        )
        for step in available_steps
    })
    subset = [full_task_order[index] for index in inferred_indices]
    print(
        '[checkpoint_eval] closure partial run: '
        'no exact diagonal checkpoints available; '
        f'inferred task subset from available steps {available_steps}: '
        f'{subset}'
    )
    return subset


def resolve_train_run_log_path(exp_dir: Path) -> Path | None:
    candidates = [
        exp_dir.parent / 'logs' / 'run.log',
        exp_dir.parent.parent / 'logs' / 'run.log',
        exp_dir.parent / 'logs' / 'train.log',
        exp_dir.parent.parent / 'logs' / 'train.log',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def parse_metrics_from_run_log_line(line: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for segment in line.split(' - '):
        if ':' not in segment:
            continue
        key, value = segment.split(':', 1)
        key = key.strip()
        value = value.strip()
        if not key or '/' not in key:
            continue
        try:
            metrics[key] = float(value)
        except ValueError:
            continue
    return metrics


def extract_train_log_diagonal_scores(
    *,
    exp_dir: Path,
    target_steps: list[int],
    metric: str,
) -> dict[int, float]:
    run_log_path = resolve_train_run_log_path(exp_dir)
    if run_log_path is None:
        return {}

    pending_steps = {int(step) for step in target_steps}
    scores_by_step: dict[int, float] = {}
    for raw_line in run_log_path.read_text(
        encoding='utf-8',
        errors='ignore',
    ).splitlines():
        match = TRAINING_GLOBAL_STEP_RE.search(raw_line)
        if match is None:
            continue
        step = int(match.group(1))
        if step not in pending_steps:
            continue
        metrics = parse_metrics_from_run_log_line(raw_line)
        if not metrics:
            continue
        try:
            score = extract_primary_metric(
                metrics,
                metric=metric,
                data_source='reasoning_gym',
            )
        except ValueError:
            continue
        scores_by_step[step] = float(score)
    return scores_by_step


def metric_priority(metric_name: str) -> tuple[int, int]:
    prefix_order = {'mean': 0, 'maj': 1, 'best': 2}
    prefix = metric_name.split('@', 1)[0]
    match = re.search(r'@(\d+)', metric_name)
    n_value = int(match.group(1)) if match else -1
    return (prefix_order.get(prefix, 99), -n_value)


def extract_primary_metric(
    metrics: dict[str, float],
    *,
    metric: str = 'auto',
    data_source: str | None = None,
) -> float:
    candidates: list[tuple[tuple[int, tuple[int, int], str], float]] = []
    for key, value in metrics.items():
        match = METRIC_KEY_RE.match(key)
        if match is None:
            continue
        payload = match.groupdict()
        if data_source is not None and payload['data_source'] != data_source:
            continue
        if metric == 'acc' and payload['var_name'] != 'acc':
            continue
        if metric == 'reward' and payload['var_name'] != 'reward':
            continue
        section_priority = 0 if payload['section'] == 'val-core' else 1
        if metric == 'auto':
            var_priority = 0 if payload['var_name'] == 'acc' else 1
        else:
            var_priority = 0
        candidates.append(
            (
                (
                    section_priority,
                    var_priority,
                    metric_priority(payload['metric_name']),
                    key,
                ),
                float(value),
            )
        )

    if not candidates:
        raise ValueError(
            'no primary metric matched '
            f'metric={metric!r}, data_source={data_source!r}; '
            f'available={sorted(metrics)}'
        )
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parse_task_exp_pairs(pairs: list[str]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for item in pairs:
        if '=' not in item:
            raise ValueError(
                f'invalid --single-task-exp item {item!r}; expected TASK=DIR'
            )
        task_name, path_text = item.split('=', 1)
        if not task_name:
            raise ValueError(
                f'empty task name in --single-task-exp item {item!r}'
            )
        mapping[task_name] = Path(path_text).expanduser().resolve()
    return mapping


def ensure_ray_initialized(config) -> None:
    import ray  # noqa: PLC0415
    from omegaconf import OmegaConf  # noqa: PLC0415
    from verl.trainer.constants_ppo import (  # noqa: PLC0415
        get_ppo_ray_runtime_env,
    )

    if ray.is_initialized():
        return

    default_runtime_env = get_ppo_ray_runtime_env()
    ray_init_kwargs = config.ray_kwargs.get('ray_init', {})
    runtime_env_kwargs = ray_init_kwargs.get('runtime_env', {})
    runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
    runtime_env_container = OmegaConf.to_container(
        runtime_env,
        resolve=False,
    ) or {}
    if not isinstance(runtime_env_container, dict):
        raise TypeError(
            'ray runtime_env must materialize to a mapping; '
            f'got {type(runtime_env_container).__name__}'
        )
    runtime_env_container['env_vars'] = merge_runtime_env_passthrough_env_vars(
        runtime_env_container.get('env_vars')
    )
    ray_init_kwargs = OmegaConf.create(
        {
            **ray_init_kwargs,
            'runtime_env': runtime_env_container,
        }
    )
    ray.init(**OmegaConf.to_container(ray_init_kwargs))


def load_exp_config(
    exp_dir: Path,
    *,
    method_id: str,
    repo_root: Path,
    benchmark_root: Path,
):
    install_runtime_context(
        method_id=method_id,
        repo_root=repo_root,
        benchmark_root=benchmark_root,
    )

    from omegaconf import OmegaConf  # noqa: PLC0415

    config_path = exp_dir / '.hydra' / 'config.yaml'
    if not config_path.is_file():
        raise FileNotFoundError(f'missing hydra config: {config_path}')

    loader_module_name, _ = resolve_runtime_hooks(method_id)
    loader_module = importlib.import_module(loader_module_name)
    config = OmegaConf.load(config_path)
    return loader_module.load_and_merge_task_config(config)


def build_single_task_eval_config(
    base_config,
    *,
    method_id: str | None = None,
    task_name: str,
    val_size_per_task: int,
    val_batch_size: int | None,
    rollout_gpu_memory_utilization: float | None,
    smoke_mode: bool = False,
):
    from omegaconf import OmegaConf, open_dict  # noqa: PLC0415

    config = OmegaConf.create(
        OmegaConf.to_container(base_config, resolve=False)
    )
    task_payload = OmegaConf.select(
        config,
        f'reasoning_gym.datasets.{task_name}',
    )
    if task_payload is None:
        raise ValueError(f'unknown task {task_name!r} in config')

    eval_dataset_size = max(1, int(val_size_per_task))
    current_train_batch_size = int(
        OmegaConf.select(
            config,
            'data.train_batch_size',
            default=eval_dataset_size,
        )
    )
    current_gen_batch_size = int(
        OmegaConf.select(
            config,
            'data.gen_batch_size',
            default=current_train_batch_size,
        )
    )
    eval_train_batch_size = max(
        1,
        min(
            eval_dataset_size,
            current_train_batch_size,
            current_gen_batch_size,
        ),
    )

    with open_dict(config):
        config.reasoning_gym.datasets = OmegaConf.create(
            {task_name: task_payload}
        )
        config.reasoning_gym.dataset_size = eval_dataset_size
        config.data.train_batch_size = eval_train_batch_size
        config.data.gen_batch_size = eval_train_batch_size
        if OmegaConf.select(
            config,
            'actor_rollout_ref.actor.ppo_mini_batch_size',
        ):
            config.actor_rollout_ref.actor.ppo_mini_batch_size = (
                eval_train_batch_size
            )
        if OmegaConf.select(
            config,
            'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu',
        ):
            config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 1
        config.data.val_batch_size = (
            int(val_batch_size)
            if val_batch_size is not None
            else eval_dataset_size
        )
        config.data.validation_shuffle = False
        config.trainer.logger = ['console']
        actor_checkpoint_cfg = OmegaConf.select(
            config,
            'actor_rollout_ref.actor.checkpoint',
        )
        if actor_checkpoint_cfg is None:
            config.actor_rollout_ref.actor.checkpoint = OmegaConf.create(
                {}
            )
        config.actor_rollout_ref.actor.checkpoint.load_contents = [
            'model'
        ]
        config.actor_rollout_ref.actor.checkpoint.save_contents = []
        rollout_cfg = OmegaConf.select(config, 'actor_rollout_ref.rollout')
        if rollout_cfg is not None:
            config.actor_rollout_ref.rollout.enforce_eager = True
            config.actor_rollout_ref.rollout.cudagraph_capture_sizes = None
            config.actor_rollout_ref.rollout.enable_sleep_mode = False
            config.actor_rollout_ref.rollout.free_cache_engine = False
            if smoke_mode:
                current_rollout_n = int(
                    OmegaConf.select(
                        config,
                        'actor_rollout_ref.rollout.n',
                        default=1,
                    )
                )
                config.actor_rollout_ref.rollout.n = max(
                    1,
                    min(current_rollout_n, 1),
                )
        if rollout_gpu_memory_utilization is not None:
            config.actor_rollout_ref.rollout.gpu_memory_utilization = float(
                rollout_gpu_memory_utilization
            )
        if rollout_cfg is not None:
            try:
                from verl.workers.config.rollout import (  # noqa: PLC0415
                    RolloutConfig,
                )
            except Exception:  # pragma: no cover
                RolloutConfig = None
            if RolloutConfig is not None:
                allowed_rollout_keys = set(
                    inspect.signature(RolloutConfig).parameters
                )
                stale_rollout_keys = [
                    key
                    for key in list(config.actor_rollout_ref.rollout.keys())
                    if not key.startswith('_')
                    and key not in allowed_rollout_keys
                ]
                for key in stale_rollout_keys:
                    del config.actor_rollout_ref.rollout[key]
        if smoke_mode:
            current_max_response_length = int(
                OmegaConf.select(
                    config,
                    'data.max_response_length',
                    default=128,
                )
            )
            config.data.max_response_length = max(
                1,
                min(current_max_response_length, 128),
            )
        visible_accelerators = detect_visible_accelerator_count()
        if visible_accelerators is not None:
            current_n_gpus_per_node = int(
                OmegaConf.select(
                    config,
                    'trainer.n_gpus_per_node',
                    default=max(1, visible_accelerators),
                )
            )
            config.trainer.n_gpus_per_node = max(
                1,
                min(current_n_gpus_per_node, visible_accelerators),
            )
        if method_id is not None:
            eval_support = load_eval_support_module(method_id)
            if eval_support is not None and hasattr(
                eval_support,
                'prepare_eval_config',
            ):
                config = eval_support.prepare_eval_config(config)
    return config


def prepare_method_eval_runtime(method_id: str) -> None:
    eval_support = load_eval_support_module(method_id)
    if eval_support is None or not hasattr(
        eval_support,
        'prepare_eval_runtime',
    ):
        return
    eval_support.prepare_eval_runtime()


def build_trainer(
    *,
    method_id: str,
    config,
    repo_root: Path,
    benchmark_root: Path,
):
    install_runtime_context(
        method_id=method_id,
        repo_root=repo_root,
        benchmark_root=benchmark_root,
    )

    from verl.utils.device import auto_set_device  # noqa: PLC0415

    auto_set_device(config)
    prepare_method_eval_runtime(method_id)
    ensure_ray_initialized(config)

    from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: PLC0415
    from verl.trainer.ppo.reward import load_reward_manager  # noqa: PLC0415
    from verl.trainer.ppo.utils import (  # noqa: PLC0415
        need_critic,
        need_reference_policy,
    )
    from verl.utils import hf_processor, hf_tokenizer  # noqa: PLC0415
    from verl.utils.config import validate_config  # noqa: PLC0415
    from verl.utils.fs import copy_to_local  # noqa: PLC0415


    _, runner_module_name = resolve_runtime_hooks(method_id)
    runner_module = importlib.import_module(runner_module_name)
    runner = instantiate_runtime_runner(runner_module)

    actor_rollout_cls, ray_worker_group_cls = runner.add_actor_rollout_worker(
        config
    )
    runner.add_critic_worker(config)
    runner.add_ref_policy_worker(config, actor_rollout_cls)

    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    local_path = copy_to_local(
        config.actor_rollout_ref.model.path,
        use_shm=config.actor_rollout_ref.model.get('use_shm', False),
    )
    trust_remote_code = config.data.get('trust_remote_code', False)
    tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
    processor = hf_processor(
        local_path,
        trust_remote_code=trust_remote_code,
        use_fast=True,
    )

    reward_kwargs = config.reward_model.get('reward_kwargs', {})
    reward_fn = load_reward_manager(
        config,
        tokenizer,
        num_examine=0,
        **reward_kwargs,
    )
    val_reward_fn = load_reward_manager(
        config,
        tokenizer,
        num_examine=1,
        **reward_kwargs,
    )

    resource_pool_manager = runner.init_resource_pool_mgr(config)
    train_dataset, val_dataset = prepare_datasets(
        config,
        tokenizer,
        valid_ratio=1.0,
    )
    eval_support = load_eval_support_module(method_id)
    if eval_support is not None and hasattr(
        eval_support,
        'prepare_eval_train_dataset',
    ):
        config, train_dataset = eval_support.prepare_eval_train_dataset(
            config=config,
            train_dataset=train_dataset,
        )
    trainer = RayPPOTrainer(
        config=config,
        tokenizer=tokenizer,
        processor=processor,
        role_worker_mapping=runner.role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    trainer.init_workers()
    return trainer


def maybe_activate_task(
    trainer,
    *,
    method_id: str,
    task_name: str,
) -> None:
    eval_support = load_eval_support_module(method_id)
    if eval_support is None or not hasattr(
        eval_support,
        'activate_eval_task',
    ):
        return
    eval_support.activate_eval_task(trainer, task_name=task_name)


def validate_and_get_metrics(
    trainer,
    *,
    method_id: str,
    task_name: str,
    checkpoint_dir: Path | None,
) -> dict[str, float]:
    checkpoint_label = (
        'baseline' if checkpoint_dir is None else checkpoint_dir.name
    )
    start_time = time.monotonic()
    print(
        '[checkpoint_eval] validate:start '
        f'task={task_name} checkpoint={checkpoint_label}',
        flush=True,
    )
    if checkpoint_dir is not None:
        actor_checkpoint_dir = checkpoint_dir / 'actor'
        load_path = (
            actor_checkpoint_dir
            if actor_checkpoint_dir.is_dir()
            else checkpoint_dir
        )
        trainer.actor_rollout_wg.load_checkpoint(str(load_path))
        checkpoint_name = checkpoint_dir.name
        if checkpoint_name.startswith('global_step_'):
            trainer.global_steps = int(
                checkpoint_name.split('global_step_')[-1]
            )
    else:
        trainer.global_steps = 0

    maybe_activate_task(
        trainer,
        method_id=method_id,
        task_name=task_name,
    )
    metrics = trainer._validate()
    elapsed = time.monotonic() - start_time
    print(
        '[checkpoint_eval] validate:done '
        f'task={task_name} checkpoint={checkpoint_label} '
        f'duration_sec={elapsed:.1f} metric_keys={sorted(metrics.keys())}',
        flush=True,
    )
    return metrics


def evaluate_single_task_checkpoint(
    *,
    method_id: str,
    repo_root: Path,
    benchmark_root: Path,
    exp_dir: Path,
    task_name: str,
    metric: str,
    checkpoint_steps: list[int],
    val_size_per_task: int,
    val_batch_size: int | None,
    include_baseline: bool,
    rollout_gpu_memory_utilization: float | None,
) -> tuple[list[float], float | None]:
    import ray  # noqa: PLC0415

    smoke_mode = any('smoke' in part.lower() for part in exp_dir.parts)
    base_config = load_exp_config(
        exp_dir,
        method_id=method_id,
        repo_root=repo_root,
        benchmark_root=benchmark_root,
    )
    task_config = build_single_task_eval_config(
        base_config,
        method_id=method_id,
        task_name=task_name,
        val_size_per_task=val_size_per_task,
        val_batch_size=val_batch_size,
        rollout_gpu_memory_utilization=rollout_gpu_memory_utilization,
        smoke_mode=smoke_mode,
    )

    baseline_score = None
    if include_baseline:
        baseline_score = compute_and_cache_shared_baseline_score(
            method_id=method_id,
            repo_root=repo_root,
            benchmark_root=benchmark_root,
            task_config=task_config,
            task_name=task_name,
            metric=metric,
        )

    trainer = build_trainer(
        method_id=method_id,
        config=task_config,
        repo_root=repo_root,
        benchmark_root=benchmark_root,
    )

    scores: list[float] = []
    try:
        for step in checkpoint_steps:
            checkpoint_dir = exp_dir / f'global_step_{step}'
            if not checkpoint_dir.is_dir():
                raise FileNotFoundError(
                    f'missing checkpoint dir: {checkpoint_dir}'
                )
            metrics = validate_and_get_metrics(
                trainer,
                method_id=method_id,
                task_name=task_name,
                checkpoint_dir=checkpoint_dir,
            )
            scores.append(
                extract_primary_metric(
                    metrics,
                    metric=metric,
                    data_source='reasoning_gym',
                )
            )
    finally:
        ray.shutdown()
    return scores, baseline_score


def evaluate_checkpoint_cl(
    *,
    method_id: str,
    repo_root: Path,
    benchmark_root: Path,
    exp_dir: Path,
    eval_mode: str,
    selection: str,
    val_size_per_task: int,
    val_batch_size: int | None,
    baseline_enabled: bool,
    metric: str,
    steps: list[int] | None,
    tasks: list[str] | None,
    single_task_exp: list[str] | None,
    rollout_gpu_memory_utilization: float | None,
    base_ability_input: Path | None = None,
) -> dict[str, object]:
    base_config = load_exp_config(
        exp_dir,
        method_id=method_id,
        repo_root=repo_root,
        benchmark_root=benchmark_root,
    )
    full_task_order = list(base_config.reasoning_gym.datasets.keys())
    available_steps = list_global_steps(exp_dir)
    steps_per_task = int(base_config.crl.steps_per_task)
    if eval_mode == 'full_matrix':
        task_names = resolve_eval_task_names(
            full_task_order,
            tasks=tasks,
            available_steps=available_steps,
        )
        if steps is None:
            target_steps = build_eval_target_steps(
                task_names,
                full_task_order=full_task_order,
                steps_per_task=steps_per_task,
            )
            checkpoint_steps = select_target_steps(
                available_steps,
                target_steps,
                selection=selection,
            )
        else:
            checkpoint_steps = [int(step) for step in steps]

        if len(checkpoint_steps) != len(task_names):
            raise ValueError(
                'Need a square evaluation matrix: '
                f'{len(task_names)} tasks but '
                f'{len(checkpoint_steps)} checkpoint steps.'
            )

        perf_matrix: list[list[float | None]] = [
            [None for _ in task_names] for _ in checkpoint_steps
        ]
        baseline_scores: list[float] | None = (
            [] if baseline_enabled else None
        )

        for task_index, task_name in enumerate(task_names):
            scores, baseline_score = evaluate_single_task_checkpoint(
                method_id=method_id,
                repo_root=repo_root,
                benchmark_root=benchmark_root,
                exp_dir=exp_dir,
                task_name=task_name,
                metric=metric,
                checkpoint_steps=checkpoint_steps,
                val_size_per_task=val_size_per_task,
                val_batch_size=val_batch_size,
                include_baseline=baseline_enabled,
                rollout_gpu_memory_utilization=rollout_gpu_memory_utilization,
            )
            if baseline_scores is not None:
                if baseline_score is None:
                    raise ValueError(
                        'baseline evaluation did not return a '
                        f'score for {task_name}'
                    )
                baseline_scores.append(float(baseline_score))
            for row_index, score in enumerate(scores):
                perf_matrix[row_index][task_index] = float(score)
        final_checkpoint_step = (
            None if not checkpoint_steps else int(checkpoint_steps[-1])
        )
    elif eval_mode == 'closure':
        default_diagonal_steps = build_eval_target_steps(
            full_task_order,
            full_task_order=full_task_order,
            steps_per_task=steps_per_task,
        )
        train_log_diagonal_scores = extract_train_log_diagonal_scores(
            exp_dir=exp_dir,
            target_steps=default_diagonal_steps,
            metric=metric,
        )
        train_log_diagonal_steps = sorted(train_log_diagonal_scores)
        if (
            tasks is None
            and available_steps
            and max(available_steps) >= max(default_diagonal_steps)
            and all(
                step in train_log_diagonal_scores
                for step in default_diagonal_steps
            )
        ):
            task_names = list(full_task_order)
            print(
                '[checkpoint_eval] closure using train-log diagonal for '
                f'{len(task_names)} tasks; final checkpoint only needs '
                f'step {max(available_steps)}'
            )
        else:
            combined_diagonal_steps = sorted({
                *available_steps,
                *train_log_diagonal_steps,
            })
            task_names = resolve_closure_task_names(
                full_task_order,
                tasks=tasks,
                available_steps=combined_diagonal_steps,
                steps_per_task=steps_per_task,
            )
        if not task_names:
            raise ValueError('no tasks selected for closure evaluation')

        if steps is None:
            diagonal_target_steps = build_eval_target_steps(
                task_names,
                full_task_order=full_task_order,
                steps_per_task=steps_per_task,
            )
        else:
            diagonal_target_steps = [int(step) for step in steps]
            if len(diagonal_target_steps) != len(task_names):
                raise ValueError(
                    'closure eval expects one diagonal checkpoint per task: '
                    f'{len(task_names)} tasks but '
                    f'{len(diagonal_target_steps)} steps'
                )

        if not diagonal_target_steps:
            raise ValueError('no diagonal checkpoint steps selected')
        if not available_steps:
            raise ValueError(
                'closure eval requires at least one staged checkpoint step'
            )

        final_checkpoint_step = int(
            select_target_steps(
                available_steps,
                [max(diagonal_target_steps)],
                selection=selection,
            )[0]
        )
        perf_matrix = [[None for _ in task_names] for _ in task_names]
        baseline_scores = [] if baseline_enabled else None
        diagonal_steps: list[int] = []
        diagonal_sources: list[str] = []

        for task_index, task_name in enumerate(task_names):
            target_diagonal_step = int(diagonal_target_steps[task_index])
            logged_diagonal_score = train_log_diagonal_scores.get(
                target_diagonal_step
            )
            task_checkpoint_steps: list[int] = []
            if logged_diagonal_score is None:
                diagonal_step = int(
                    select_target_steps(
                        available_steps,
                        [target_diagonal_step],
                        selection=selection,
                    )[0]
                )
                diagonal_steps.append(diagonal_step)
                diagonal_sources.append('checkpoint')
                task_checkpoint_steps.append(diagonal_step)
            else:
                diagonal_step = target_diagonal_step
                diagonal_steps.append(diagonal_step)
                diagonal_sources.append('train_log')
            if final_checkpoint_step not in task_checkpoint_steps:
                task_checkpoint_steps.append(final_checkpoint_step)
            scores, baseline_score = evaluate_single_task_checkpoint(
                method_id=method_id,
                repo_root=repo_root,
                benchmark_root=benchmark_root,
                exp_dir=exp_dir,
                task_name=task_name,
                metric=metric,
                checkpoint_steps=task_checkpoint_steps,
                val_size_per_task=val_size_per_task,
                val_batch_size=val_batch_size,
                include_baseline=baseline_enabled,
                rollout_gpu_memory_utilization=rollout_gpu_memory_utilization,
            )
            if baseline_scores is not None:
                if baseline_score is None:
                    raise ValueError(
                        'baseline evaluation did not return a '
                        f'score for {task_name}'
                    )
                baseline_scores.append(float(baseline_score))
            if logged_diagonal_score is None:
                diagonal_score = float(scores[0])
            else:
                diagonal_score = float(logged_diagonal_score)
            perf_matrix[task_index][task_index] = diagonal_score
            perf_matrix[-1][task_index] = float(scores[-1])
        checkpoint_steps = list(diagonal_steps)
    else:
        raise ValueError(f'unknown eval_mode: {eval_mode!r}')

    single_task_final = None
    single_task_selected_steps = None
    if single_task_exp:
        single_task_final = []
        single_task_selected_steps = {}
        task_to_exp_dir = parse_task_exp_pairs(single_task_exp)
        missing = sorted(set(task_names) - set(task_to_exp_dir))
        if missing:
            raise ValueError(f'missing tasks in --single-task-exp: {missing}')

        for task_name in task_names:
            single_exp_dir = task_to_exp_dir[task_name]
            single_exp_cfg = load_exp_config(
                single_exp_dir,
                method_id=method_id,
                repo_root=repo_root,
                benchmark_root=benchmark_root,
            )
            single_available_steps = list_global_steps(single_exp_dir)
            selected_step = select_target_steps(
                single_available_steps,
                [int(single_exp_cfg.crl.steps_per_task)],
                selection=selection,
            )[0]
            scores, _ = evaluate_single_task_checkpoint(
                method_id=method_id,
                repo_root=repo_root,
                benchmark_root=benchmark_root,
                exp_dir=single_exp_dir,
                task_name=task_name,
                metric=metric,
                checkpoint_steps=[selected_step],
                val_size_per_task=val_size_per_task,
                val_batch_size=val_batch_size,
                include_baseline=False,
                rollout_gpu_memory_utilization=rollout_gpu_memory_utilization,
            )
            single_task_final.append(float(scores[0]))
            single_task_selected_steps[task_name] = int(selected_step)

    cl_metrics = continual_learning_metrics(
        perf_matrix,
        baseline=baseline_scores,
        single_task_final=single_task_final,
    )
    payload = {
        'exp_dir': str(exp_dir.resolve()),
        'eval_mode': eval_mode,
        'tasks': task_names,
        'steps_per_task': steps_per_task,
        'available_checkpoint_steps': available_steps,
        'selected_checkpoint_steps': checkpoint_steps,
        'selected_diagonal_sources': (
            None if eval_mode != 'closure' else diagonal_sources
        ),
        'final_checkpoint_step': final_checkpoint_step,
        'val_size_per_task': int(val_size_per_task),
        'val_batch_size': (
            None if val_batch_size is None else int(val_batch_size)
        ),
        'metric': metric,
        'baseline': baseline_scores,
        'single_task_selected_checkpoint_steps': single_task_selected_steps,
        'single_task_final': single_task_final,
        'perf': perf_matrix,
        'cl_metrics': cl_metrics,
    }
    if base_ability_input is not None:
        payload['base_ability'] = json.loads(
            base_ability_input.resolve().read_text(encoding='utf-8')
        )
    return payload


def write_checkpoint_eval_output(
    payload: dict[str, object],
    *,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
