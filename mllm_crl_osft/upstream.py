from __future__ import annotations

import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent

DEFAULT_MLLM_CRL_UPSTREAM_ROOT = WORKSPACE_ROOT / "rlvr-crl-4npu" / "mllm-crl"
DEFAULT_VERL_UPSTREAM_ROOT = WORKSPACE_ROOT / "rlvr-crl-4npu" / "verl"
DEFAULT_MINI_TRAINER_SRC_ROOT = WORKSPACE_ROOT / "mini_trainer" / "src"


def _resolve_env_path(env_name: str, default_path: Path) -> Path:
    raw_value = os.environ.get(env_name)
    return Path(raw_value).resolve() if raw_value else default_path.resolve()


def ensure_upstream_paths() -> None:
    candidate_paths = [
        PROJECT_ROOT.resolve(),
        _resolve_env_path("MLLM_CRL_UPSTREAM_ROOT", DEFAULT_MLLM_CRL_UPSTREAM_ROOT),
        _resolve_env_path("VERL_UPSTREAM_ROOT", DEFAULT_VERL_UPSTREAM_ROOT),
        _resolve_env_path("MINI_TRAINER_SRC_ROOT", DEFAULT_MINI_TRAINER_SRC_ROOT),
    ]
    missing_paths = [path for path in candidate_paths[1:] if not path.exists()]
    if missing_paths:
        missing_text = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            "Missing required upstream paths for mllm-crl-osft: " + missing_text
        )
    for path in reversed(candidate_paths):
        path_text = str(path)
        if path_text not in sys.path:
            sys.path.insert(0, path_text)
