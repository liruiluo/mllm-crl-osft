from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    HydraCallback = Callable[[object, object], int | None]

REPO_ROOT = Path(__file__).resolve().parents[1]

ModuleAttr = TypeVar('ModuleAttr')


def ensure_repo_root() -> Path:
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    return REPO_ROOT


def load_attr(module_name: str, attr_name: str) -> ModuleAttr:
    ensure_repo_root()
    module = import_module(module_name)
    return getattr(module, attr_name)


def load_hydra_symbols():
    ensure_repo_root()
    hydra = import_module('hydra')
    omegaconf = import_module('omegaconf')
    return hydra, omegaconf.DictConfig, omegaconf.OmegaConf


def wants_help_flag(argv: Sequence[str]) -> bool:
    return any(item in ('-h', '--help') for item in argv)


def print_hydra_entrypoint_help(
    *,
    program_name: str,
    summary: str,
    config_name: str,
) -> None:
    lines = [
        f'Usage: {program_name} [HYDRA_OVERRIDE ...]',
        '',
        summary,
        '',
        f'Hydra config: conf/{config_name}.yaml',
        'Pass overrides as Hydra key=value arguments.',
    ]
    print('\n'.join(lines))


def run_hydra_entrypoint(
    *,
    argv: Sequence[str],
    program_name: str,
    summary: str,
    config_name: str,
    callback: HydraCallback,
) -> int:
    if wants_help_flag(argv):
        print_hydra_entrypoint_help(
            program_name=program_name,
            summary=summary,
            config_name=config_name,
        )
        return 0

    try:
        hydra, _, omega_conf = load_hydra_symbols()
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise SystemExit(
            f'Hydra and OmegaConf are required for {program_name}'
        ) from exc

    config_root = REPO_ROOT / 'conf'

    @hydra.main(
        config_path=str(config_root),
        config_name=config_name,
        version_base=None,
    )
    def hydra_entry(cfg) -> None:
        result = callback(cfg, omega_conf)
        if result is not None:
            raise SystemExit(result)

    hydra_entry()
    return 0
