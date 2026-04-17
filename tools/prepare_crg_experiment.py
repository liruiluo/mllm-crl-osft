from __future__ import annotations

import json
import sys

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

prepare_experiment_from_payload = load_attr(
    'continual_reasoning_gym.orchestration',
    'prepare_experiment_from_payload',
)


def hydra_callback(cfg, omega_conf) -> int | None:
    payload = prepare_experiment_from_payload(
        omega_conf.to_container(cfg, resolve=True)
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return None


def main() -> int:
    return run_hydra_entrypoint(
        argv=sys.argv[1:],
        program_name='tools/prepare_crg_experiment.py',
        summary='Prepare a benchmark-owned CRG experiment manifest via Hydra.',
        config_name='prepare_experiment',
        callback=hydra_callback,
    )


if __name__ == '__main__':
    raise SystemExit(main())
