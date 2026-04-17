from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TreeDiffSummary:
    differing: tuple[str, ...] = ()
    missing_local: tuple[str, ...] = ()
    local_only: tuple[str, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (
            self.differing
            or self.missing_local
            or self.local_only
        )

    def lines(self) -> list[str]:
        lines: list[str] = []
        lines.extend(f'DIFF {path}' for path in self.differing)
        lines.extend(f'MISSING_LOCAL {path}' for path in self.missing_local)
        lines.extend(f'LOCAL_ONLY {path}' for path in self.local_only)
        return lines


def should_ignore_path(path: Path) -> bool:
    if '__pycache__' in path.parts:
        return True
    return path.suffix in {'.pyc'}


def compare_tree_contents(
    upstream_root: Path,
    local_root: Path,
) -> TreeDiffSummary:
    differing: list[str] = []
    missing_local: list[str] = []
    local_only: list[str] = []

    for upstream_path in sorted(upstream_root.rglob('*')):
        if upstream_path.is_dir():
            continue
        rel = upstream_path.relative_to(upstream_root)
        if should_ignore_path(rel):
            continue
        local_path = local_root / rel
        rel_str = rel.as_posix()
        if not local_path.exists():
            missing_local.append(rel_str)
            continue
        if upstream_path.read_bytes() != local_path.read_bytes():
            differing.append(rel_str)

    for local_path in sorted(local_root.rglob('*')):
        if local_path.is_dir():
            continue
        rel = local_path.relative_to(local_root)
        if should_ignore_path(rel):
            continue
        upstream_path = upstream_root / rel
        if not upstream_path.exists():
            local_only.append(rel.as_posix())

    return TreeDiffSummary(
        differing=tuple(differing),
        missing_local=tuple(missing_local),
        local_only=tuple(local_only),
    )


def materialize_git_subtree(
    *,
    upstream_repo: Path,
    upstream_ref: str,
    subtree: str,
    destination: Path,
) -> Path:
    archive_path = destination / 'upstream-subtree.tar'
    with archive_path.open('wb') as handle:
        subprocess.run(
            [
                'git',
                '-C',
                str(upstream_repo),
                'archive',
                '--format=tar',
                upstream_ref,
                subtree,
            ],
            check=True,
            stdout=handle,
        )
    extract_root = destination / 'extract'
    extract_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            'tar',
            '-xf',
            str(archive_path),
            '-C',
            str(extract_root),
        ],
        check=True,
    )
    return extract_root / subtree


def check_subtree_matches_upstream(
    *,
    local_subtree_root: Path,
    upstream_repo: Path,
    upstream_ref: str = 'origin/master',
    subtree: str = 'mllm_crl',
) -> TreeDiffSummary:
    with tempfile.TemporaryDirectory() as temp_dir:
        upstream_root = materialize_git_subtree(
            upstream_repo=upstream_repo,
            upstream_ref=upstream_ref,
            subtree=subtree,
            destination=Path(temp_dir),
        )
        return compare_tree_contents(
            upstream_root=upstream_root,
            local_root=local_subtree_root,
        )
