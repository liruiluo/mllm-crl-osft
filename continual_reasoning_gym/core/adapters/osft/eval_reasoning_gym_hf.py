from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer

from continual_reasoning_gym.core.adapters.osft.upstream import ensure_upstream_paths

ensure_upstream_paths()

reasoning_gym = importlib.import_module('reasoning_gym')
reasoning_gym_utils = importlib.import_module('reasoning_gym.utils')
compute_score = importlib.import_module(
    'continual_reasoning_gym.integration.reward_bridge'
).compute_score


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _task_specs_from_config(
    task_config_path: Path,
) -> tuple[list[tuple[str, dict]], str]:
    cfg = OmegaConf.load(task_config_path)
    task_specs = []
    for name, ds in cfg.reasoning_gym.datasets.items():
        params = (
            OmegaConf.to_container(ds.config, resolve=True)
            if 'config' in ds
            else {}
        )
        task_specs.append((name, params))
    return task_specs, cfg.reasoning_gym.developer_prompt


def _build_prompt(tokenizer, developer_prompt: str, question: str) -> str:
    chat = []
    if developer_prompt:
        chat.append({'role': 'system', 'content': developer_prompt})
    chat.append({'role': 'user', 'content': question})
    return tokenizer.apply_chat_template(
        chat,
        tokenize=False,
        add_generation_prompt=True,
    )


def _build_result(
    model_path: Path,
    task_config_path: Path,
    examples_per_task: int,
    max_prompt_length: int,
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
    all_task_results: list[dict],
) -> dict:
    mean_score = 0.0
    if all_task_results:
        mean_score = sum(
            item['mean_score'] for item in all_task_results
        ) / len(all_task_results)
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
    task_specs, developer_prompt_key = _task_specs_from_config(
        task_config_path
    )
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}')
    if start_task_index < 0 or start_task_index > len(task_specs):
        raise ValueError(
            'start_task_index must be in '
            f'[0, {len(task_specs)}], got {start_task_index}'
        )
    developer_prompt = reasoning_gym_utils.SYSTEM_PROMPTS[
        developer_prompt_key
    ]

    print(
        f'[eval] loading model={model_path} device={device} '
        f'examples_per_task={examples_per_task} '
        f'max_new_tokens={max_new_tokens}',
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )
    tokenizer.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=(
            torch.bfloat16 if device.type != 'cpu' else torch.float32
        ),
    )
    model.to(device)
    model.eval()

    all_task_results: list[dict] = (
        [] if initial_task_results is None else list(initial_task_results)
    )
    with torch.no_grad():
        for task_index in range(start_task_index, len(task_specs)):
            task_name, task_params = task_specs[task_index]
            print(
                f'[eval] task {task_index + 1}/{len(task_specs)} '
                f'start: {task_name}',
                flush=True,
            )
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
                    _build_prompt(
                        tokenizer,
                        developer_prompt,
                        row['question'],
                    )
                    for row in batch_rows
                ]
                inputs = tokenizer(
                    prompt_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=max_prompt_length,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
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
                        index, prompt_lengths[index] :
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
                    'mean_score': (
                        sum(scores) / len(scores) if scores else 0.0
                    ),
                    'num_examples': len(scores),
                    'examples': examples,
                }
            )
            latest_result = all_task_results[-1]
            print(
                f'[eval] task {task_index + 1}/{len(task_specs)} '
                f'done: {task_name} '
                f"mean_score={latest_result['mean_score']:.4f}",
                flush=True,
            )
            if output_path is not None:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(
                    json.dumps(
                        _build_result(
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
                    )
                )

    result = _build_result(
        model_path=model_path,
        task_config_path=task_config_path,
        examples_per_task=examples_per_task,
        max_prompt_length=max_prompt_length,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        device=device,
        all_task_results=all_task_results,
    )
    print(f"[eval] overall mean_score={result['mean_score']:.4f}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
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
        device=_resolve_device(args.device),
        output_path=args.output,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {'mean_score': result['mean_score'], 'output': str(args.output)}
        )
    )


if __name__ == '__main__':
    main()
