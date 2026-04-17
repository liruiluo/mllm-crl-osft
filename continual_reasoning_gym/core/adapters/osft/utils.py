from __future__ import annotations

import argparse
import importlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
from omegaconf import DictConfig, ListConfig, OmegaConf

from continual_reasoning_gym.core.adapters.osft.config import OSFTConfig
from continual_reasoning_gym.core.task_config import (
    load_and_merge_task_config,
    load_task_config,
)


def cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if hasattr(config, 'get'):
        return config.get(key, default)
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def cfg_get_bool(config: Any, key: str, *, default: bool) -> bool:
    return bool(cfg_get(config, key, default))


def normalize_target_patterns(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, ListConfig)):
        return [str(item) for item in value]
    raise TypeError(f'Unsupported target_patterns type: {type(value)!r}')

def load_osft_config(config: Any) -> OSFTConfig:
    raw_osft = cfg_get(config, 'osft', None)
    if raw_osft is None:
        model_config = cfg_get(config, 'model', None)
        raw_osft = cfg_get(model_config, 'osft', None)
    if raw_osft is None:
        return OSFTConfig()
    return OSFTConfig(
        enabled=cfg_get_bool(raw_osft, 'enabled', default=False),
        rank_ratio=float(cfg_get(raw_osft, 'rank_ratio', 0.5)),
        target_patterns=normalize_target_patterns(
            cfg_get(raw_osft, 'target_patterns', [])
        ),
        initialize_osft=cfg_get_bool(
            raw_osft,
            'initialize_osft',
            default=True,
        ),
        fsdp2_lazy_init=cfg_get_bool(
            raw_osft,
            'fsdp2_lazy_init',
            default=False,
        ),
        upcast_dtype=str(cfg_get(raw_osft, 'upcast_dtype', 'float32')),
        output_dtype=str(cfg_get(raw_osft, 'output_dtype', 'bfloat16')),
        require_patch_hit=cfg_get_bool(
            raw_osft,
            'require_patch_hit',
            default=True,
        ),
        verify_actor_only=cfg_get_bool(
            raw_osft,
            'verify_actor_only',
            default=True,
        ),
        log_patch_summary=cfg_get_bool(
            raw_osft,
            'log_patch_summary',
            default=True,
        ),
        skip_svd_on_resume=cfg_get_bool(
            raw_osft,
            'skip_svd_on_resume',
            default=True,
        ),
        resume_mode=str(cfg_get(raw_osft, 'resume_mode', 'disable')),
        resume_from_path=str(cfg_get(raw_osft, 'resume_from_path', '')),
    )


def sanitize_profiler_configs(config: DictConfig) -> DictConfig:
    was_struct = OmegaConf.is_struct(config)
    OmegaConf.set_struct(config, value=False)

    for node_path in (
        'actor_rollout_ref.actor.profiler',
        'actor_rollout_ref.ref.profiler',
        'critic.profiler',
        'reward_model.profiler',
    ):
        profiler_cfg = OmegaConf.select(config, node_path)
        if profiler_cfg is None:
            continue
        if bool(profiler_cfg.get('enable', False)):
            continue
        profiler_cfg['tool_config'] = {}

    OmegaConf.set_struct(config, value=was_struct)
    return config


def propagate_resume_config_to_osft(config: DictConfig) -> DictConfig:
    was_struct = OmegaConf.is_struct(config)
    OmegaConf.set_struct(config, value=False)

    osft_cfg = OmegaConf.select(config, 'actor_rollout_ref.osft')
    if osft_cfg is None:
        OmegaConf.set_struct(config, value=was_struct)
        return config

    osft_cfg['resume_mode'] = str(
        OmegaConf.select(config, 'trainer.resume_mode', default='disable')
    )
    resume_from_path = OmegaConf.select(
        config,
        'trainer.resume_from_path',
        default='',
    )
    osft_cfg['resume_from_path'] = (
        '' if resume_from_path is None else str(resume_from_path)
    )

    OmegaConf.set_struct(config, value=was_struct)
    return config


def prepare_osft_training_config(
    config: DictConfig,
    *,
    prefer_existing: bool = False,
) -> DictConfig:
    config = load_and_merge_task_config(
        config,
        prefer_existing=prefer_existing,
    )
    config = sanitize_profiler_configs(config)
    config = propagate_resume_config_to_osft(config)
    return config


def expected_crl_batches_yielded(global_step: int, dataloader_len: int) -> int:
    if global_step < 0:
        raise ValueError(
            f'global_step must be non-negative, got {global_step}'
        )
    if dataloader_len <= 0:
        raise ValueError(
            f'dataloader_len must be positive, got {dataloader_len}'
        )
    return global_step % dataloader_len


def expected_crl_dataset_state(
    global_step: int,
    steps_per_task: int,
    task_count: int,
) -> dict[str, int]:
    if global_step < 0:
        raise ValueError(
            f'global_step must be non-negative, got {global_step}'
        )
    if steps_per_task <= 0:
        raise ValueError(
            f'steps_per_task must be positive, got {steps_per_task}'
        )
    if task_count <= 0:
        raise ValueError(f'task_count must be positive, got {task_count}')

    train_steps = max(global_step - 1, 0)
    task_idx = (train_steps // steps_per_task) % task_count
    return {
        'task_idx': int(task_idx),
        'train_steps': int(train_steps),
    }


def repair_crl_dataloader_state_dict(
    state_dict: dict,
    *,
    global_step: int,
    dataloader_len: int,
    train_batch_size: int,
    steps_per_task: int,
    task_count: int,
) -> tuple[dict, bool]:
    if train_batch_size <= 0:
        raise ValueError(
            f'train_batch_size must be positive, got {train_batch_size}'
        )

    repaired_state = deepcopy(state_dict)
    expected_batches = expected_crl_batches_yielded(
        global_step,
        dataloader_len,
    )
    expected_dataset = expected_crl_dataset_state(
        global_step=global_step,
        steps_per_task=steps_per_task,
        task_count=task_count,
    )
    changed = False

    if repaired_state.get('_num_yielded') != expected_batches:
        repaired_state['_num_yielded'] = expected_batches
        changed = True

    if repaired_state.get('_sampler_iter_yielded') != expected_batches:
        repaired_state['_sampler_iter_yielded'] = expected_batches
        changed = True

    sampler_iter_state = repaired_state.get('_sampler_iter_state')
    if sampler_iter_state is None:
        sampler_iter_state = {}
        repaired_state['_sampler_iter_state'] = sampler_iter_state
        changed = True

    expected_samples = expected_batches * train_batch_size
    if sampler_iter_state.get('samples_yielded') != expected_samples:
        sampler_iter_state['samples_yielded'] = expected_samples
        changed = True

    dataset_state = repaired_state.get('dataset_state')
    if dataset_state is None:
        dataset_state = {}
        repaired_state['dataset_state'] = dataset_state
        changed = True

    for key, value in expected_dataset.items():
        if dataset_state.get(key) != value:
            dataset_state[key] = value
            changed = True

    return repaired_state, changed


def resolve_device(device_arg: str) -> torch.device:
    if torch is None:
        raise RuntimeError('torch is required for OSFT evaluation')
    if device_arg != 'auto':
        return torch.device(device_arg)
    if hasattr(torch, 'npu') and torch.npu.is_available():
        return torch.device('npu:0')
    if torch.cuda.is_available():
        return torch.device('cuda:0')
    return torch.device('cpu')


def task_specs_from_config(
    task_config_path: Path,
) -> tuple[list[tuple[str, dict]], str]:
    cfg = load_task_config(task_config_path)
    task_specs = []
    for name, ds in cfg.reasoning_gym.datasets.items():
        params = (
            OmegaConf.to_container(ds.config, resolve=True)
            if 'config' in ds
            else {}
        )
        task_specs.append((name, params))
    return task_specs, cfg.reasoning_gym.developer_prompt


def build_prompt(tokenizer, developer_prompt: str, question: str) -> str:
    chat = []
    if developer_prompt:
        chat.append({'role': 'system', 'content': developer_prompt})
    chat.append({'role': 'user', 'content': question})
    return tokenizer.apply_chat_template(
        chat,
        tokenize=False,
        add_generation_prompt=True,
    )


def build_eval_result(
    model_path: Path,
    task_config_path: Path,
    examples_per_task: int,
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    all_task_results: list[dict],
) -> dict:
    mean_score = (
        sum(item['mean_score'] for item in all_task_results)
        / len(all_task_results)
        if all_task_results
        else 0.0
    )
    return {
        'model_path': str(model_path),
        'task_config_path': str(task_config_path),
        'examples_per_task': examples_per_task,
        'max_prompt_length': max_prompt_length,
        'max_new_tokens': max_new_tokens,
        'temperature': temperature,
        'device': str(device),
        'mean_score': mean_score,
        'task_results': all_task_results,
    }


def evaluate_model(
    model_path: Path,
    task_config_path: Path,
    examples_per_task: int,
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    output_path: Path | None = None,
    batch_size: int = 1,
    start_task_index: int = 0,
    initial_task_results: list[dict] | None = None,
) -> dict:
    reasoning_gym = importlib.import_module('reasoning_gym')
    reasoning_gym_utils = importlib.import_module('reasoning_gym.utils')
    transformers = importlib.import_module('transformers')
    reward_bridge = importlib.import_module(
        'continual_reasoning_gym.integration.reward_bridge'
    )
    auto_model_class = transformers.AutoModelForCausalLM
    auto_tokenizer_class = transformers.AutoTokenizer
    compute_score = reward_bridge.compute_score

    task_specs, developer_prompt_key = task_specs_from_config(task_config_path)
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}')
    if start_task_index < 0 or start_task_index > len(task_specs):
        raise ValueError(
            'start_task_index must be in '
            f'[0, {len(task_specs)}], got {start_task_index}'
        )
    developer_prompt = reasoning_gym_utils.SYSTEM_PROMPTS[developer_prompt_key]

    tokenizer = auto_tokenizer_class.from_pretrained(
        model_path,
        trust_remote_code=True,
    )
    tokenizer.padding_side = 'left'
    model = auto_model_class.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device.type != 'cpu' else torch.float32,
    )
    model.to(device)
    model.eval()

    all_task_results = (
        [] if initial_task_results is None else list(initial_task_results)
    )
    with torch.no_grad():
        for task_index in range(start_task_index, len(task_specs)):
            task_name, task_params = task_specs[task_index]
            dataset = list(
                reasoning_gym.create_dataset(
                    task_name,
                    seed=2 + task_index * 1000,
                    size=examples_per_task,
                    **task_params,
                )
            )
            scores = []
            examples = []
            for start in range(0, len(dataset), batch_size):
                batch_rows = dataset[start : start + batch_size]
                prompt_texts = [
                    build_prompt(tokenizer, developer_prompt, row['question'])
                    for row in batch_rows
                ]
                inputs = tokenizer(
                    prompt_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=max_prompt_length,
                )
                inputs = {
                    key: value.to(device) for key, value in inputs.items()
                }
                do_sample = temperature > 0
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    pad_token_id=(
                        tokenizer.pad_token_id or tokenizer.eos_token_id
                    ),
                    eos_token_id=tokenizer.eos_token_id,
                )
                prompt_lengths = inputs['attention_mask'].sum(dim=1).tolist()
                for index, row in enumerate(batch_rows):
                    completion_tokens = generated[
                        index,
                        prompt_lengths[index] :,
                    ]
                    completion_text = tokenizer.decode(
                        completion_tokens,
                        skip_special_tokens=True,
                    )
                    score = float(
                        compute_score(
                            data_source='reasoning_gym',
                            solution_str=completion_text,
                            ground_truth=row['answer'],
                        )
                    )
                    scores.append(score)
                    examples.append(
                        {
                            'question': row['question'],
                            'ground_truth': row['answer'],
                            'prediction': completion_text,
                            'score': score,
                        }
                    )
            all_task_results.append(
                {
                    'task_name': task_name,
                    'mean_score': sum(scores) / len(scores) if scores else 0.0,
                    'num_examples': len(scores),
                    'examples': examples,
                }
            )
            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(
                        build_eval_result(
                            model_path=model_path,
                            task_config_path=task_config_path,
                            examples_per_task=examples_per_task,
                            max_prompt_length=max_prompt_length,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            device=device,
                            all_task_results=all_task_results,
                        ),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding='utf-8',
                )

    return build_eval_result(
        model_path=model_path,
        task_config_path=task_config_path,
        examples_per_task=examples_per_task,
        max_prompt_length=max_prompt_length,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
        all_task_results=all_task_results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            'Evaluate a HF checkpoint on the Reasoning Gym task stream.'
        )
    )
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--task-config', type=Path, required=True)
    parser.add_argument('--examples-per-task', type=int, default=4)
    parser.add_argument('--max-prompt-length', type=int, default=512)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if hasattr(torch, 'cuda') and torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch, 'npu') and torch.npu.is_available():
        torch.npu.manual_seed_all(args.seed)

    result = evaluate_model(
        model_path=args.model_path,
        task_config_path=args.task_config,
        examples_per_task=args.examples_per_task,
        max_prompt_length=args.max_prompt_length,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        device=resolve_device(args.device),
        output_path=args.output,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(
        json.dumps(
            {'mean_score': result['mean_score'], 'output': str(args.output)}
        )
    )


if __name__ == '__main__':
    main()
