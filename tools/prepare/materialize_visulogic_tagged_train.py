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

materialize_tagged_visulogic_train_jsonl = load_attr(
    'continual_reasoning_gym.integration.vlm_verl_dataset',
    'materialize_tagged_visulogic_train_jsonl',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Materialize a non-leaky tagged VisuLogic train JSONL for VLM '
            'vanilla-singletask / vanilla-crl VERL runners. By default this '
            'requires every training row to have a tag either already in the '
            'input row or supplied by --tag-map.'
        )
    )
    parser.add_argument('--input-jsonl', type=Path, required=False)
    parser.add_argument('--out-jsonl', type=Path, required=False)
    parser.add_argument('--tag-map', type=Path, default=None)
    parser.add_argument('--manifest-path', type=Path, default=None)
    parser.add_argument('--id-field', type=str, default='id')
    parser.add_argument('--tag-field', type=str, default=None)
    parser.add_argument(
        '--allow-partial',
        action='store_true',
        help='write rows even if some are still untagged; not safe for full CRL/singletask baseline',
    )
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    return parser


def run_self_test() -> dict[str, object]:
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        input_jsonl = root / 'visulogic_train_qwen.jsonl'
        tag_map = root / 'tags.jsonl'
        out_jsonl = root / 'visulogic_train_qwen_tagged.jsonl'
        input_jsonl.write_text(
            '\n'.join(
                [
                    json.dumps({'id': '00000', 'question': 'q0', 'answer': 'A'}),
                    json.dumps({'id': '00001', 'question': 'q1', 'answer': 'B'}),
                ]
            )
            + '\n',
            encoding='utf-8',
        )
        tag_map.write_text(
            '\n'.join(
                [
                    json.dumps({'id': '00000', 'tag': 'Quantitative Reasoning'}),
                    json.dumps({'id': '00001', 'tag': 'Spatial Reasoning'}),
                ]
            )
            + '\n',
            encoding='utf-8',
        )
        result = materialize_tagged_visulogic_train_jsonl(
            input_jsonl=input_jsonl,
            out_jsonl=out_jsonl,
            tag_map_path=tag_map,
        )
        manifest = json.loads(result.manifest_path.read_text(encoding='utf-8'))
        return {
            'passed': (
                result.total_count == 2
                and result.missing_count == 0
                and manifest['safe_for_full_vlm_crl_or_singletask'] is True
            ),
            'result': result.to_dict(),
            'manifest': manifest,
        }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(run_self_test(), ensure_ascii=False, indent=2))
        return 0
    if args.input_jsonl is None or args.out_jsonl is None:
        parser.error('--input-jsonl and --out-jsonl are required unless --self-test')
    try:
        result = materialize_tagged_visulogic_train_jsonl(
            input_jsonl=args.input_jsonl.resolve(),
            out_jsonl=args.out_jsonl.resolve(),
            manifest_path=(
                args.manifest_path.resolve()
                if args.manifest_path is not None
                else None
            ),
            tag_map_path=args.tag_map.resolve() if args.tag_map is not None else None,
            id_field=args.id_field,
            tag_field=args.tag_field,
            strict_complete=not args.allow_partial,
            force=args.force,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
