from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HydraSearchpathContext:
    searchpath: str
    source: str


@dataclass(frozen=True)
class ModelPathContext:
    model_path: str
    source: str


def build_default_hydra_searchpath_candidates(
    repo_root: Path | None = None,
) -> tuple[tuple[str, Path], ...]:
    repo_root = (
        Path(__file__).resolve().parents[2]
        if repo_root is None
        else repo_root.resolve()
    )
    workspace_root = repo_root.parent
    env_override = os.environ.get('CRG_HYDRA_SEARCHPATH', '').strip()
    if env_override:
        return (
            (
                'env_override',
                Path(env_override.removeprefix('file://')),
            ),
        )
    return (
        (
            'workspace_root_verl',
            workspace_root / 'verl' / 'verl' / 'trainer' / 'config',
        ),
        ('workspace_verl', Path('/workspace/verl/verl/trainer/config')),
        ('root_verl', Path('/verl/verl/trainer/config')),
        (
            'local_mllm_crl_verl',
            workspace_root
            / 'mllm-crl'
            / 'verl'
            / 'verl'
            / 'trainer'
            / 'config',
        ),
    )


def build_default_model_path_candidates(
    repo_root: Path | None = None,
) -> tuple[tuple[str, Path], ...]:
    repo_root = (
        Path(__file__).resolve().parents[2]
        if repo_root is None
        else repo_root.resolve()
    )
    workspace_root = repo_root.parent
    env_override = os.environ.get('CRG_MODEL_PATH', '').strip()
    if env_override:
        return (
            (
                'env_override',
                Path(env_override),
            ),
        )
    return (
        (
            'workspace_root_models',
            workspace_root / 'models' / 'Qwen3-4B',
        ),
        (
            'workspace_models',
            Path('/workspace/models/Qwen3-4B'),
        ),
        (
            'legacy_root_models_zhangguoxi',
            Path('/models/zhangguoxi/Qwen3-4B'),
        ),
        (
            'legacy_root_models_plain',
            Path('/models/Qwen3-4B'),
        ),
    )


def normalize_searchpath_candidate(
    candidate: Path | tuple[str, Path],
) -> tuple[str, Path]:
    if isinstance(candidate, tuple):
        source, path = candidate
        return str(source), Path(path)
    return 'custom_candidate', Path(candidate)


def normalize_model_path_candidate(
    candidate: Path | tuple[str, Path],
) -> tuple[str, Path]:
    return normalize_searchpath_candidate(candidate)


def resolve_default_hydra_searchpath_context(
    candidates: list[Path | tuple[str, Path]] | None = None,
) -> HydraSearchpathContext:
    if candidates is None:
        candidates = list(build_default_hydra_searchpath_candidates())

    normalized_candidates = [
        normalize_searchpath_candidate(candidate) for candidate in candidates
    ]
    for source, candidate in normalized_candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return HydraSearchpathContext(
                searchpath=f'file://{resolved}',
                source=source,
            )

    raise FileNotFoundError(
        'missing VERL hydra config searchpath; tried: '
        + ', '.join(str(path) for _, path in normalized_candidates)
    )


def resolve_default_hydra_searchpath(
    candidates: list[Path | tuple[str, Path]] | None = None,
) -> str:
    return resolve_default_hydra_searchpath_context(candidates).searchpath


def resolve_default_model_path_context(
    candidates: list[Path | tuple[str, Path]] | None = None,
    *,
    fallback: str = '/models/zhangguoxi/Qwen3-4B',
) -> ModelPathContext:
    if candidates is None:
        candidates = list(build_default_model_path_candidates())

    normalized_candidates = [
        normalize_model_path_candidate(candidate) for candidate in candidates
    ]
    for source, candidate in normalized_candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return ModelPathContext(
                model_path=str(resolved),
                source=source,
            )

    return ModelPathContext(
        model_path=fallback,
        source='canonical_default',
    )


def resolve_default_model_path(
    candidates: list[Path | tuple[str, Path]] | None = None,
    *,
    fallback: str = '/models/zhangguoxi/Qwen3-4B',
) -> str:
    return resolve_default_model_path_context(
        candidates,
        fallback=fallback,
    ).model_path


def classify_hydra_searchpath(searchpath: str) -> str:
    normalized = searchpath.strip().removeprefix('file://')
    resolved = Path(normalized)
    if resolved == Path('/verl/verl/trainer/config'):
        return 'root_verl'
    resolved_text = str(resolved)
    if resolved_text.endswith('/mllm-crl/verl/verl/trainer/config'):
        return 'local_mllm_crl_verl'
    if resolved_text.endswith('/verl/verl/trainer/config'):
        return 'workspace_root_verl'
    if resolved == Path('/workspace/verl/verl/trainer/config'):
        return 'workspace_verl'
    return 'explicit_or_custom'


def classify_model_path(model_path: str) -> str:
    resolved = Path(model_path.strip())
    resolved_text = str(resolved)
    if resolved == Path('/models/zhangguoxi/Qwen3-4B'):
        return 'legacy_root_models_zhangguoxi'
    if resolved == Path('/models/Qwen3-4B'):
        return 'legacy_root_models_plain'
    if resolved == Path('/workspace/models/Qwen3-4B'):
        return 'workspace_models'
    if resolved_text.endswith('/models/Qwen3-4B'):
        return 'workspace_root_models'
    return 'explicit_or_custom'


def build_hydra_runtime_context(
    searchpath: str,
    *,
    source: str | None = None,
) -> dict[str, str]:
    return {
        'hydra_searchpath': searchpath,
        'hydra_searchpath_source': (
            classify_hydra_searchpath(searchpath)
            if source is None
            else source
        ),
        'hydra_searchpath_kind': 'runtime-substrate',
    }


def build_model_runtime_context(
    model_path: str,
    *,
    source: str | None = None,
) -> dict[str, str]:
    return {
        'model_path': model_path,
        'model_path_source': (
            classify_model_path(model_path)
            if source is None
            else source
        ),
        'model_path_kind': 'runtime-substrate',
    }


def remap_path_into_repo(
    path: Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    repo_root = (
        Path(__file__).resolve().parents[2]
        if repo_root is None
        else repo_root.expanduser().resolve()
    )
    candidate = path.expanduser().resolve(strict=False)

    matching_indexes = [
        index
        for index, part in enumerate(candidate.parts)
        if part == repo_root.name
    ]
    mapped_candidates: list[Path] = []
    for index in reversed(matching_indexes):
        relative_parts = candidate.parts[index + 1 :]
        mapped = repo_root.joinpath(*relative_parts)
        if mapped.exists():
            mapped_candidates.append(mapped.resolve())

    workspace_root = repo_root.parent
    legacy_artifact_indexes = [
        index
        for index in range(len(candidate.parts) - 1)
        if candidate.parts[index] == 'artifacts'
        and candidate.parts[index + 1] == repo_root.name
    ]
    for index in reversed(legacy_artifact_indexes):
        relative_parts = candidate.parts[index + 2 :]
        mapped = (
            workspace_root
            / '运行产物'
            / '实验产物'
            / repo_root.name
        ).joinpath(*relative_parts)
        if mapped.exists():
            mapped_candidates.append(mapped.resolve())

    canonical_artifact_indexes = [
        index
        for index in range(len(candidate.parts) - 2)
        if candidate.parts[index] == '运行产物'
        and candidate.parts[index + 1] == '实验产物'
        and candidate.parts[index + 2] == repo_root.name
    ]
    for index in reversed(canonical_artifact_indexes):
        relative_parts = candidate.parts[index + 3 :]
        mapped = (
            workspace_root
            / '运行产物'
            / '实验产物'
            / repo_root.name
        ).joinpath(*relative_parts)
        if mapped.exists():
            mapped_candidates.append(mapped.resolve())

    workspace_indexes = [
        index
        for index, part in enumerate(candidate.parts)
        if part == workspace_root.name
    ]
    for index in reversed(workspace_indexes):
        relative_parts = candidate.parts[index + 1 :]
        mapped = workspace_root.joinpath(*relative_parts)
        if mapped.exists():
            mapped_candidates.append(mapped.resolve())

    if mapped_candidates:
        try:
            candidate.relative_to(repo_root)
        except ValueError:
            return mapped_candidates[0]
        return candidate if candidate.exists() else mapped_candidates[0]

    if candidate.exists():
        return candidate

    return candidate
