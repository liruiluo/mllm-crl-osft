from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path

try:
    from tools.bootstrap_repo import REPO_ROOT, load_attr
except ModuleNotFoundError:  # pragma: no cover
    REPO_ROOT_FOR_BOOTSTRAP = Path(__file__).resolve().parents[2]
    repo_root_str = str(REPO_ROOT_FOR_BOOTSTRAP)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from crg_repo_bootstrap_loader import load_bootstrap_attrs

    REPO_ROOT, load_attr = load_bootstrap_attrs(
        anchor_file=__file__,
        depth=2,
        names=('REPO_ROOT', 'load_attr'),
    )

install_runtime_context = load_attr(
    'continual_reasoning_gym.integration',
    'install_runtime_context',
)
resolve_train_module_name = load_attr(
    'continual_reasoning_gym.core.methods',
    'resolve_train_module_name',
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'Run a method adapter train module with benchmark-owned '
            'runtime-context wiring.'
        )
    )
    parser.add_argument('--method-id', required=True)
    parser.add_argument('--method-root', type=Path, required=True)
    parser.add_argument('--trainer-config-name', default='ppo_trainer')
    parser.add_argument('--hydra-override', action='append', default=[])
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    method_root = args.method_root.resolve()
    install_runtime_context(
        method_id=args.method_id,
        repo_root=method_root,
        benchmark_root=REPO_ROOT,
    )
    train_module = resolve_train_module_name(args.method_id)

    sys.argv = [
        train_module,
        '--config-name',
        args.trainer_config_name,
        '--',
        *args.hydra_override,
    ]
    runpy.run_module(train_module, run_name='__main__')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
