from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from tools.bootstrap_repo import load_attr
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attr

    load_attr = load_bootstrap_attr(
        anchor_file=__file__,
        depth=2,
        name='load_attr',
    )

draft_visulogic_train_tag_map = load_attr(
    'continual_reasoning_gym.integration.visulogic_train_tagging',
    'draft_visulogic_train_tag_map',
)
run_visulogic_train_tagging_self_test = load_attr(
    'continual_reasoning_gym.integration.visulogic_train_tagging',
    'run_visulogic_train_tagging_self_test',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Draft a non-eval-leaky VisuLogic train tag map from the released '
            'train-side solution JSONL. The output is heuristic metadata, not '
            'an official row-level label release.'
        )
    )
    parser.add_argument('--solution-jsonl', type=Path, default=None)
    parser.add_argument('--train-jsonl', type=Path, default=None)
    parser.add_argument('--out-jsonl', type=Path, default=None)
    parser.add_argument('--manifest-path', type=Path, default=None)
    parser.add_argument('--allow-missing-train-ids', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        result = run_visulogic_train_tagging_self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result['passed'] else 1
    for name in ('solution_jsonl', 'out_jsonl'):
        if getattr(args, name) is None:
            parser.error(f'--{name.replace("_", "-")} is required unless --self-test')
    try:
        result = draft_visulogic_train_tag_map(
            solution_jsonl=args.solution_jsonl.resolve(),
            train_jsonl=args.train_jsonl.resolve() if args.train_jsonl else None,
            out_jsonl=args.out_jsonl.resolve(),
            manifest_path=args.manifest_path.resolve() if args.manifest_path else None,
            force=args.force,
            allow_missing_train_ids=args.allow_missing_train_ids,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
