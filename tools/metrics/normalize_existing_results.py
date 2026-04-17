from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

normalize_method_payload = importlib.import_module(
    'continual_reasoning_gym.evaluation'
).normalize_method_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Normalize existing OSFT / SplitLoRA result files into '
            'Continual Reasoning Gym format.'
        )
    )
    parser.add_argument(
        '--method',
        choices=['osft', 'splitlora'],
        required=True,
    )
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding='utf-8'))
    normalized = normalize_method_payload(args.method, payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(normalized, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    print(json.dumps(normalized['summary'], ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
