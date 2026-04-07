from __future__ import annotations

import argparse
import json
from pathlib import Path

from continual_reasoning_gym.results import BenchmarkResultBundle


def normalize_osft(payload: dict) -> dict:
    bundle = BenchmarkResultBundle(
        method_id='osft',
        task_names=list(payload['task_names']),
        performance_matrix=list(payload['perf_matrix']),
        fwt_value=payload.get('metrics', {}).get('zero_shot_forward_transfer'),
    )
    return {
        'method_id': 'osft',
        'source_format': 'mllm-crl-osft',
        'task_names': payload['task_names'],
        'performance_matrix': payload['perf_matrix'],
        'summary': bundle.summarize(),
        'raw_metrics': payload.get('metrics', {}),
    }


def normalize_splitlora(payload: dict) -> dict:
    bundle = BenchmarkResultBundle(
        method_id='splitlora',
        task_names=list(payload['tasks']),
        performance_matrix=list(payload['perf']),
        fwt_value=payload.get('cl_metrics', {}).get('zero_shot_forward_transfer'),
    )
    return {
        'method_id': 'splitlora',
        'source_format': 'splitlora-crl',
        'task_names': payload['tasks'],
        'performance_matrix': payload['perf'],
        'summary': bundle.summarize(),
        'raw_metrics': payload.get('cl_metrics', {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Normalize existing OSFT / SplitLoRA result files into Continual Reasoning Gym format.')
    parser.add_argument('--method', choices=['osft', 'splitlora'], required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding='utf-8'))
    if args.method == 'osft':
        normalized = normalize_osft(payload)
    else:
        normalized = normalize_splitlora(payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(normalized['summary'], ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
