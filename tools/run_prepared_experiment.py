from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from tools.bootstrap_repo import (
        load_attr,
        run_hydra_entrypoint,
    )
except ModuleNotFoundError:  # pragma: no cover
    from bootstrap_repo import (
        load_attr,
        run_hydra_entrypoint,
    )

run_prepared_experiment = load_attr(
    'continual_reasoning_gym.orchestration.run_execution',
    'run_prepared_experiment',
)


def hydra_callback(cfg, omega_conf) -> int | None:
    payload = omega_conf.to_container(cfg, resolve=True)
    args = argparse.Namespace(
        run_root=Path(payload['run_root']).resolve()
        if payload.get('run_root') not in (None, '')
        else None,
        manifest=Path(payload['manifest']).resolve()
        if payload.get('manifest') not in (None, '')
        else None,
        stage=str(payload.get('stage', 'train')),
        dry_run=bool(payload.get('dry_run', False)),
        print_command_only=bool(payload.get('print_command_only', False)),
    )
    return run_prepared_experiment(args)


def main() -> int:
    return run_hydra_entrypoint(
        argv=sys.argv[1:],
        program_name='tools/run_prepared_experiment.py',
        summary='Run a prepared benchmark-owned CRG train/eval manifest.',
        config_name='run_prepared_experiment',
        callback=hydra_callback,
    )


if __name__ == '__main__':
    raise SystemExit(main())
