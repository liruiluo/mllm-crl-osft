from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


BOOTSTRAP_MODULE_NAME = '_crg_bootstrap_repo'


def resolve_repo_root(*, anchor_file: str | Path, depth: int) -> Path:
    return Path(anchor_file).resolve().parents[depth]


def load_bootstrap_module(*, anchor_file: str | Path, depth: int) -> ModuleType:
    repo_root = resolve_repo_root(anchor_file=anchor_file, depth=depth)
    bootstrap_path = repo_root / 'tools' / 'bootstrap_repo.py'
    spec = importlib.util.spec_from_file_location(
        BOOTSTRAP_MODULE_NAME,
        bootstrap_path,
    )
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(
            f'could not load bootstrap repo module from {bootstrap_path}'
        )
    bootstrap_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap_module)
    return bootstrap_module


def load_bootstrap_attrs(
    *,
    anchor_file: str | Path,
    depth: int,
    names: Sequence[str],
) -> tuple[object, ...]:
    bootstrap_module = load_bootstrap_module(
        anchor_file=anchor_file,
        depth=depth,
    )
    return tuple(getattr(bootstrap_module, name) for name in names)


def load_bootstrap_attr(
    *,
    anchor_file: str | Path,
    depth: int,
    name: str,
) -> object:
    (attr,) = load_bootstrap_attrs(
        anchor_file=anchor_file,
        depth=depth,
        names=(name,),
    )
    return attr
