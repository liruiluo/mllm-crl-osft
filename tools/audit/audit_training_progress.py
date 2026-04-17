from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ANSI_RE = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')
REAL_STEP_RE = re.compile(r'\bstep:(\d+)\s+-\s+global_seqlen/')
PROGRESS_RE = re.compile(r'Training Progress:.*?\|\s*(\d+)/(\d+)')


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub('', text)


def extract_training_progress(text: str) -> dict[str, int | None]:
    clean = strip_ansi(text)
    real_steps = REAL_STEP_RE.findall(clean)
    progress = PROGRESS_RE.findall(clean)
    latest_real_step = int(real_steps[-1]) if real_steps else None
    latest_progress_current = int(progress[-1][0]) if progress else None
    latest_progress_total = int(progress[-1][1]) if progress else None
    return {
        'latest_real_step': latest_real_step,
        'latest_progress_current': latest_progress_current,
        'latest_progress_total': latest_progress_total,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Extract real training step/progress from a CRG train log '
            'without confusing timing_s/step for step counters.'
        )
    )
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--tail-bytes', type=int, default=200000)
    parser.add_argument('--json', action='store_true')
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    text = args.log.read_text(errors='ignore')
    if args.tail_bytes > 0:
        text = text[-args.tail_bytes :]
    payload = extract_training_progress(text)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for key, value in payload.items():
            print(f'{key}={value}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
