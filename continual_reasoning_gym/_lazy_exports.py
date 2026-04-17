from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import TypeAlias

ExportTarget: TypeAlias = tuple[str, str]
ExportMap: TypeAlias = Mapping[str, ExportTarget]


def build_lazy_exports(
    module_name: str,
    module_globals: dict[str, object],
    export_map: ExportMap,
    *,
    extra_names: Sequence[str] = (),
) -> tuple[list[str], Callable[[str], object], Callable[[], list[str]]]:
    export_names = [*export_map, *extra_names]

    def __getattr__(name: str):
        try:
            target_module_name, attr_name = export_map[name]
        except KeyError as exc:
            raise AttributeError(
                f'module {module_name!r} has no attribute {name!r}'
            ) from exc
        value = getattr(importlib.import_module(target_module_name), attr_name)
        module_globals[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(module_globals) | set(export_names))

    return export_names, __getattr__, __dir__
