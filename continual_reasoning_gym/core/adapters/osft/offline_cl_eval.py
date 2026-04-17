from __future__ import annotations

import json
import os
import re
import sys
from contextlib import suppress
from pathlib import Path

from continual_reasoning_gym.evaluation.metrics import (
    average_accuracy,
    backward_transfer,
)

STEP_RE = re.compile(r'step:(\d+) ')
VAL_ACC_RE = re.compile(r'val-core/reasoning_gym/acc/mean@1:([0-9.]+)')
TRAIN_SCORE_RE = re.compile(r'critic/score/mean:([0-9.]+)')


def resolve_first_existing(
    env_name: str,
    candidates: list[Path],
) -> Path:
    env_value = os.environ.get(env_name)
    if env_value:
        candidate = Path(env_value).resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(
            f'{env_name} points to a missing path: {candidate}'
        )

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved
    raise FileNotFoundError(
        f'missing required path for {env_name}; tried: '
        + ', '.join(str(path) for path in candidates)
    )


def install_osft_import_context(
    *,
    snapshot_root: Path,
    benchmark_root: Path,
) -> dict[str, str]:
    home = Path.home()
    workspace_root = benchmark_root.parent
    env_map = {
        'MLLM_CRL_UPSTREAM_ROOT': str(
            resolve_first_existing(
                'MLLM_CRL_UPSTREAM_ROOT',
                [
                    workspace_root / 'mllm-crl',
                    benchmark_root,
                    snapshot_root,
                ],
            )
        ),
        'VERL_UPSTREAM_ROOT': str(
            resolve_first_existing(
                'VERL_UPSTREAM_ROOT',
                [
                    Path('/verl'),
                    workspace_root / 'verl',
                    workspace_root / 'mllm-crl' / 'verl',
                    workspace_root / 'rlvr-crl-4npu' / 'verl',
                    home / 'huawei_share' / 'rlvr-crl-4npu' / 'verl',
                    home / 'huawei_share' / 'rlvr-crl' / 'verl',
                    home / 'bigai_share' / 'crlvr' / 'verl',
                ],
            )
        ),
        'MINI_TRAINER_SRC_ROOT': str(
            resolve_first_existing(
                'MINI_TRAINER_SRC_ROOT',
                [
                    workspace_root / 'mini_trainer' / 'src',
                    home / 'huawei_share' / 'mini_trainer' / 'src',
                ],
            )
        ),
    }
    os.environ.update(env_map)

    path_entries = [
        env_map['MLLM_CRL_UPSTREAM_ROOT'],
        str(benchmark_root.resolve()),
        str(snapshot_root.resolve()),
        env_map['VERL_UPSTREAM_ROOT'],
        env_map['MINI_TRAINER_SRC_ROOT'],
    ]
    for entry in reversed(path_entries):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return env_map


def load_task_names(task_config_path: Path) -> list[str]:
    from omegaconf import OmegaConf  # noqa: PLC0415

    cfg = OmegaConf.load(task_config_path)
    return list(cfg.reasoning_gym.datasets.keys())


def list_global_steps(checkpoint_root: Path) -> list[int]:
    steps: list[int] = []
    for path in checkpoint_root.glob('global_step_*'):
        if not path.is_dir():
            continue
        try:
            steps.append(int(path.name.split('global_step_')[-1]))
        except ValueError:
            continue
    return sorted(set(steps))


def resolve_osft_checkpoint_root(
    exp_dir: Path,
    *,
    final_row_output_path: Path,
) -> tuple[Path, list[int]]:
    checkpoint_root = exp_dir.resolve()
    checkpoint_steps = list_global_steps(checkpoint_root)
    if checkpoint_steps:
        return checkpoint_root, checkpoint_steps

    run_root = final_row_output_path.resolve().parents[1]
    fallback_root = run_root / 'checkpoints'
    checkpoint_steps = list_global_steps(fallback_root)
    if checkpoint_steps:
        print(
            '[osft_eval] falling back to checkpoint root: '
            f'{fallback_root} (requested exp_dir={checkpoint_root})',
            flush=True,
        )
        return fallback_root, checkpoint_steps

    raise FileNotFoundError(
        'missing OSFT checkpoints; tried '
        f'exp_dir={checkpoint_root} and fallback={fallback_root}'
    )


def resolve_osft_eval_task_names(
    full_task_order: list[str],
    checkpoint_steps: list[int],
) -> list[str]:
    if len(checkpoint_steps) < len(full_task_order):
        subset = full_task_order[: len(checkpoint_steps)]
        print(
            '[osft_eval] auto-subsetting partial run: '
            f'{len(checkpoint_steps)} checkpoints available for '
            f'{len(full_task_order)} tasks; using first {len(subset)} tasks: '
            f'{subset}',
            flush=True,
        )
        return subset
    return list(full_task_order)


def build_osft_eval_task_config(
    task_config_path: Path,
    task_names: list[str],
    *,
    output_dir: Path,
) -> Path:
    from omegaconf import OmegaConf  # noqa: PLC0415

    cfg = OmegaConf.load(task_config_path)
    full_task_order = list(cfg.reasoning_gym.datasets.keys())
    if task_names == full_task_order:
        return task_config_path

    subset_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    for task_name in list(subset_cfg.reasoning_gym.datasets.keys()):
        if task_name not in task_names:
            del subset_cfg.reasoning_gym.datasets[task_name]

    subset_path = output_dir / 'osft_eval_task_config_subset.yaml'
    OmegaConf.save(subset_cfg, subset_path)
    return subset_path


def parse_diagonal_scores(
    log_paths: list[Path],
    checkpoint_steps: list[int],
) -> tuple[dict[int, float], dict[int, str]]:
    diagonal_scores: dict[int, float] = {}
    score_sources: dict[int, str] = {}
    train_step_scores: dict[int, tuple[float, str]] = {}

    for log_path in log_paths:
        text = log_path.read_text(encoding='utf-8', errors='ignore')
        for line in text.splitlines():
            step_match = STEP_RE.search(line)
            if step_match is None:
                continue
            step = int(step_match.group(1))
            val_match = VAL_ACC_RE.search(line)
            if val_match is not None and step in checkpoint_steps:
                diagonal_scores[step] = float(val_match.group(1))
                score_sources[step] = f'log_val:{log_path}'
                continue
            train_match = TRAIN_SCORE_RE.search(line)
            if train_match is not None:
                train_step_scores[step] = (
                    float(train_match.group(1)),
                    str(log_path),
                )

    first_step = checkpoint_steps[0]
    if first_step not in diagonal_scores:
        fallback_step = first_step - 1
        if fallback_step in train_step_scores:
            score, source = train_step_scores[fallback_step]
            diagonal_scores[first_step] = score
            score_sources[first_step] = (
                f'log_train_fallback:{source}:step{fallback_step}'
            )
    return diagonal_scores, score_sources


def load_cached_single_task_score(output_path: Path) -> float | None:
    if not output_path.is_file():
        return None
    payload = json.loads(output_path.read_text(encoding='utf-8'))
    task_results = list(payload.get('task_results', []))
    if len(task_results) != 1:
        return None
    return float(task_results[0]['mean_score'])


def evaluate_missing_diagonal_scores(
    *,
    checkpoint_root: Path,
    task_config_path: Path,
    task_names: list[str],
    checkpoint_steps: list[int],
    diagonal_scores: dict[int, float],
    score_sources: dict[int, str],
    final_row_scores: list[float],
    final_row_output_path: Path,
    evaluate_model,
    resolved_device,
    examples_per_task: int,
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
) -> tuple[dict[int, float], dict[int, str]]:
    diag_dir = final_row_output_path.parent / 'osft_diagonal'
    diag_dir.mkdir(parents=True, exist_ok=True)
    final_step = checkpoint_steps[-1]

    for index, step in enumerate(checkpoint_steps):
        if step in diagonal_scores:
            continue

        if step == final_step:
            diagonal_scores[step] = float(final_row_scores[index])
            score_sources[step] = f'final_row:{final_row_output_path}'
            continue

        task_name = task_names[index]
        model_path = (
            checkpoint_root
            / f'global_step_{step}'
            / 'actor'
            / 'huggingface_osft_merged'
        )
        if not model_path.is_dir():
            raise FileNotFoundError(
                f'missing merged model for diagonal eval: {model_path}'
            )

        task_output_path = diag_dir / f'global_step_{step}_{task_name}.json'
        cached_score = load_cached_single_task_score(task_output_path)
        if cached_score is not None:
            diagonal_scores[step] = cached_score
            score_sources[step] = f'cached_single_task:{task_output_path}'
            continue

        single_task_config_path = build_osft_eval_task_config(
            task_config_path,
            [task_name],
            output_dir=diag_dir,
        )
        task_result = evaluate_model(
            model_path=model_path,
            task_config_path=single_task_config_path,
            examples_per_task=examples_per_task,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=resolved_device,
            output_path=task_output_path,
            batch_size=batch_size,
            start_task_index=0,
            initial_task_results=[],
        )
        task_results = list(task_result.get('task_results', []))
        if len(task_results) != 1:
            raise ValueError(
                'OSFT single-task diagonal eval must return exactly '
                'one task result, '
                f'got {len(task_results)} for step {step} task {task_name}'
            )
        diagonal_scores[step] = float(task_results[0]['mean_score'])
        score_sources[step] = f'single_task_eval:{task_output_path}'

    return diagonal_scores, score_sources


def compute_continual_learning_metrics(
    perf_matrix: list[list[float | None]],
) -> dict[str, float | None]:
    return {
        'avg_success_rate': average_accuracy(perf_matrix),
        'zero_shot_forward_transfer': None,
        'learning_forward_transfer': None,
        'backward_transfer': backward_transfer(
            perf_matrix,
            aggregation='final',
        ),
    }


def load_cached_final_row(
    final_row_output_path: Path,
    expected_task_count: int,
) -> tuple[dict[str, object] | None, list[dict[str, object]], int]:
    if not final_row_output_path.is_file():
        return None, [], 0

    existing = json.loads(final_row_output_path.read_text(encoding='utf-8'))
    initial_task_results = list(existing.get('task_results', []))
    start_task_index = len(initial_task_results)
    if start_task_index > expected_task_count:
        raise ValueError(
            'existing final_row_output has '
            f'{start_task_index} tasks, expected '
            f'<= {expected_task_count}'
        )
    if start_task_index == expected_task_count:
        return existing, initial_task_results, start_task_index
    return None, initial_task_results, start_task_index


def resolve_cpu_eval_thread_cap() -> int:
    default_cap = min(os.cpu_count() or 8, 8)
    thread_cap = int(os.environ.get('CRG_CPU_EVAL_THREADS', default_cap))
    if thread_cap < 1:
        raise ValueError(
            f'CRG_CPU_EVAL_THREADS must be >= 1, got {thread_cap}'
        )
    return thread_cap


def configure_cpu_torch_threads(torch_module) -> int:
    thread_cap = resolve_cpu_eval_thread_cap()
    torch_module.set_num_threads(thread_cap)
    if hasattr(torch_module, 'set_num_interop_threads'):
        with suppress(RuntimeError):
            torch_module.set_num_interop_threads(min(thread_cap, 4))
    return thread_cap


def resolve_osft_config_path(
    exp_dir: Path,
    *,
    output_path: Path,
) -> Path:
    candidates = [
        exp_dir / '.hydra' / 'config.yaml',
        output_path.resolve().parents[1] / 'hydra' / '.hydra' / 'config.yaml',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        'missing config.yaml for OSFT eval; tried: '
        + ', '.join(str(path) for path in candidates)
    )


def evaluate_osft_offline(
    *,
    snapshot_root: Path,
    benchmark_root: Path,
    exp_dir: Path,
    output_path: Path,
    final_row_output_path: Path,
    train_log_paths: list[Path],
    examples_per_task: int = 8,
    device: str = 'auto',
    temperature: float = 1.0,
    seed: int = 0,
    max_prompt_length: int = 1024,
    max_new_tokens: int = 1024,
    batch_size: int = 2,
) -> dict[str, object]:
    install_osft_import_context(
        snapshot_root=snapshot_root,
        benchmark_root=benchmark_root,
    )
    from omegaconf import OmegaConf  # noqa: PLC0415

    exp_dir = exp_dir.resolve()
    config_path = resolve_osft_config_path(
        exp_dir,
        output_path=output_path,
    )

    cfg = OmegaConf.load(config_path)
    task_config_path = Path(OmegaConf.select(cfg, 'task_config')).resolve()
    full_task_names = load_task_names(task_config_path)
    checkpoint_root, checkpoint_steps = resolve_osft_checkpoint_root(
        exp_dir,
        final_row_output_path=final_row_output_path,
    )
    task_names = resolve_osft_eval_task_names(
        full_task_names,
        checkpoint_steps,
    )
    eval_task_config_path = build_osft_eval_task_config(
        task_config_path,
        task_names,
        output_dir=final_row_output_path.parent,
    )
    final_step = checkpoint_steps[-1]
    final_model_path = (
        checkpoint_root
        / f'global_step_{final_step}'
        / 'actor'
        / 'huggingface_osft_merged'
    )
    if not final_model_path.is_dir():
        raise FileNotFoundError(
            f'missing merged final model: {final_model_path}'
        )

    cached_final_row_result, initial_task_results, start_task_index = (
        load_cached_final_row(
            final_row_output_path=final_row_output_path,
            expected_task_count=len(task_names),
        )
    )
    final_row_source = (
        'cached' if cached_final_row_result is not None else 'fresh_eval'
    )

    import torch  # noqa: PLC0415

    from continual_reasoning_gym.core.adapters.osft.eval_reasoning_gym_hf import (  # noqa: PLC0415
        _resolve_device,
        evaluate_model,
    )

    resolved_device = _resolve_device(device)
    if resolved_device.type == 'cpu':
        configure_cpu_torch_threads(torch)

    if cached_final_row_result is not None:
        final_row_result = cached_final_row_result
    else:
        torch.manual_seed(seed)
        if hasattr(torch, 'cuda') and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, 'npu') and torch.npu.is_available():
            torch.npu.manual_seed_all(seed)

        final_row_result = evaluate_model(
            model_path=final_model_path,
            task_config_path=eval_task_config_path,
            examples_per_task=examples_per_task,
            max_prompt_length=max_prompt_length,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=resolved_device,
            output_path=final_row_output_path,
            batch_size=batch_size,
            start_task_index=start_task_index,
            initial_task_results=initial_task_results,
        )

    diagonal_scores, score_sources = parse_diagonal_scores(
        [path.resolve() for path in train_log_paths],
        checkpoint_steps,
    )
    diagonal_scores, score_sources = evaluate_missing_diagonal_scores(
        checkpoint_root=checkpoint_root,
        task_config_path=task_config_path,
        task_names=task_names,
        checkpoint_steps=checkpoint_steps,
        diagonal_scores=diagonal_scores,
        score_sources=score_sources,
        final_row_scores=[
            float(item['mean_score'])
            for item in final_row_result['task_results']
        ],
        final_row_output_path=final_row_output_path,
        evaluate_model=evaluate_model,
        resolved_device=resolved_device,
        examples_per_task=examples_per_task,
        max_prompt_length=max_prompt_length,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        batch_size=batch_size,
    )

    final_row_scores = [
        float(item['mean_score']) for item in final_row_result['task_results']
    ]
    if len(final_row_scores) != len(task_names):
        raise ValueError('final row task count does not match task config')

    perf_matrix: list[list[float | None]] = [
        [None for _ in task_names] for _ in task_names
    ]
    perf_matrix[-1] = [float(score) for score in final_row_scores]
    for index, step in enumerate(checkpoint_steps):
        perf_matrix[index][index] = diagonal_scores[step]

    metrics = compute_continual_learning_metrics(perf_matrix)
    payload = {
        'exp_dir': str(checkpoint_root),
        'task_config_path': str(eval_task_config_path),
        'full_task_config_path': str(task_config_path),
        'task_names': task_names,
        'checkpoint_steps': checkpoint_steps,
        'examples_per_task': examples_per_task,
        'temperature': temperature,
        'seed': seed,
        'max_prompt_length': max_prompt_length,
        'max_new_tokens': max_new_tokens,
        'batch_size': batch_size,
        'final_model_path': str(final_model_path),
        'final_row_source': final_row_source,
        'final_row_scores': final_row_scores,
        'diagonal_scores': [
            diagonal_scores[step] for step in checkpoint_steps
        ],
        'diagonal_sources': [score_sources[step] for step in checkpoint_steps],
        'perf_matrix': perf_matrix,
        'metrics': metrics,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    return payload
