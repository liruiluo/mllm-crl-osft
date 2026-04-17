from __future__ import annotations

import importlib
import os
from pathlib import Path

DEFAULT_ATB_ROOT = Path('/usr/local/Ascend/nnal/atb/latest/atb')
ATB_ENV_DEFAULTS = {
    'ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE': '0',
    'ATB_STREAM_SYNC_EVERY_RUNNER_ENABLE': '0',
    'ATB_STREAM_SYNC_EVERY_OPERATION_ENABLE': '0',
    'ATB_OPSRUNNER_SETUP_CACHE_ENABLE': '1',
    'ATB_OPSRUNNER_KERNEL_CACHE_LOCAL_COUNT': '1',
    'ATB_OPSRUNNER_KERNEL_CACHE_GLOABL_COUNT': '5',
    'ATB_WORKSPACE_MEM_ALLOC_ALG_TYPE': '1',
    'ATB_WORKSPACE_MEM_ALLOC_GLOBAL': '1',
    'ATB_COMPARE_TILING_EVERY_KERNEL': '0',
    'ATB_HOST_TILING_BUFFER_BLOCK_NUM': '128',
    'ATB_DEVICE_TILING_BUFFER_BLOCK_NUM': '32',
    'ATB_SHARE_MEMORY_NAME_SUFFIX': '',
    'ATB_MATMUL_SHUFFLE_K_ENABLE': '1',
    'LCCL_DETERMINISTIC': '0',
    'LCCL_PARALLEL': '0',
}


def prepend_env_path(key: str, values: list[str]) -> None:
    existing_entries = [
        entry for entry in os.environ.get(key, '').split(':') if entry
    ]
    merged_entries: list[str] = []
    seen_entries = set()
    for entry in values + existing_entries:
        if entry and entry not in seen_entries:
            merged_entries.append(entry)
            seen_entries.add(entry)
    os.environ[key] = ':'.join(merged_entries)


def resolve_atb_cxx_abi() -> int:
    override = os.environ.get('CRG_MUON_ATB_CXX_ABI')
    if override is not None:
        return int(override)

    try:
        torch = importlib.import_module('torch')
    except Exception:
        return 1

    return 1 if torch.compiled_with_cxx11_abi() else 0


def resolve_atb_home_path() -> Path:
    existing_value = os.environ.get('ATB_HOME_PATH')
    if existing_value:
        return Path(existing_value).expanduser().resolve()

    base_root = Path(
        os.environ.get('CRG_MUON_ATB_ROOT', str(DEFAULT_ATB_ROOT))
    ).expanduser().resolve()
    return (base_root / f'cxx_abi_{resolve_atb_cxx_abi()}').resolve()


def ensure_atb_runtime_env() -> Path:
    atb_home_path = resolve_atb_home_path()
    atb_lib_dir = atb_home_path / 'lib'
    if not atb_lib_dir.joinpath('libatb.so').exists():
        raise FileNotFoundError(
            'ATB runtime library not found; '
            f'atb_home_path={atb_home_path}; '
            f'expected={atb_lib_dir / "libatb.so"}'
        )

    os.environ['ATB_HOME_PATH'] = str(atb_home_path)
    prepend_env_path(
        'LD_LIBRARY_PATH',
        [
            str(atb_lib_dir),
            str(atb_home_path / 'examples'),
            str(atb_home_path / 'tests' / 'atbopstest'),
        ],
    )
    prepend_env_path('PATH', [str(atb_home_path / 'bin')])

    for key, value in ATB_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)

    return atb_home_path


def maybe_prepare_atb_runtime_env() -> Path | None:
    atb_home_path = resolve_atb_home_path()
    atb_lib_path = atb_home_path / 'lib' / 'libatb.so'
    if not atb_lib_path.exists():
        return None
    return ensure_atb_runtime_env()


def patch_vllm_ascend_sleep_saved_buffers() -> bool:
    try:
        worker_module = importlib.import_module(
            'vllm_ascend.worker.worker_v1'
        )
        npu_worker = worker_module.NPUWorker
    except Exception:
        return False

    if getattr(npu_worker, 'crg_sleep_saved_buffers_patch', False):
        return True

    original_init = npu_worker.__init__

    def patched_init(self, *args, **kwargs) -> None:
        original_init(self, *args, **kwargs)
        if not hasattr(self, '_sleep_saved_buffers'):
            self._sleep_saved_buffers = {}

    npu_worker.__init__ = patched_init
    npu_worker.crg_sleep_saved_buffers_patch = True
    return True
