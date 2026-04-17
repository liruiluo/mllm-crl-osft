from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BenchmarkResultBundle = importlib.import_module(
    'continual_reasoning_gym.evaluation'
).BenchmarkResultBundle


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Compute Continual Reasoning Gym metrics from a JSON bundle.'
        )
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding='utf-8'))
    bundle = BenchmarkResultBundle(
        method_id=payload['method_id'],
        task_names=payload['task_names'],
        performance_matrix=payload['performance_matrix'],
        base_scores=payload['base_scores'],
        base_stage0_scores=payload['base_stage0_scores'],
        new_task_start_scores=payload['new_task_start_scores'],
        new_task_baseline_scores=payload['new_task_baseline_scores'],
    )
    summary = bundle.summarize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
