from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

WRAPPER_METADATA_KEYS = ('upstream_task_config', 'notes')


def resolve_config_reference(wrapper_path: Path, reference: str) -> Path:
    candidate = Path(reference).expanduser()
    if candidate.is_absolute():
        return candidate
    return (wrapper_path.parent / candidate).resolve()


def strip_wrapper_metadata(task_config: DictConfig) -> DictConfig:
    payload = OmegaConf.to_container(task_config, resolve=True)
    if not isinstance(payload, dict):
        return task_config

    for key in WRAPPER_METADATA_KEYS:
        payload.pop(key, None)
    return OmegaConf.create(payload)


def load_task_config(path: str | Path) -> DictConfig:
    config_path = Path(path).expanduser().resolve()
    task_config = OmegaConf.load(config_path)
    upstream_path = OmegaConf.select(task_config, 'upstream_task_config.path')
    if not upstream_path:
        return task_config

    upstream_config = OmegaConf.load(
        resolve_config_reference(config_path, str(upstream_path))
    )
    return OmegaConf.merge(
        upstream_config,
        strip_wrapper_metadata(task_config),
    )


def merge_task_config(
    config: DictConfig,
    task_config: DictConfig,
    *,
    prefer_existing: bool = True,
) -> DictConfig:
    was_struct = OmegaConf.is_struct(config)
    OmegaConf.set_struct(config, value=False)
    if prefer_existing:
        merged = OmegaConf.merge(task_config, config)
    else:
        merged = OmegaConf.merge(config, task_config)
    OmegaConf.set_struct(merged, value=was_struct)
    return merged


def load_and_merge_task_config(
    config: DictConfig,
    *,
    prefer_existing: bool = True,
) -> DictConfig:
    path = config.get('task_config', None)
    if not path:
        return config
    task_config = load_task_config(path)
    return merge_task_config(
        config,
        task_config,
        prefer_existing=prefer_existing,
    )
