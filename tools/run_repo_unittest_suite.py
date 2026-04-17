from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

try:
    from tools.bootstrap_repo import ensure_repo_root, wants_help_flag
except ModuleNotFoundError:  # pragma: no cover
    from bootstrap_repo import ensure_repo_root, wants_help_flag

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_discover_command(
    *,
    repo_root: Path | None = None,
    python_executable: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    root = ensure_repo_root() if repo_root is None else repo_root
    interpreter = (
        sys.executable
        if python_executable is None
        else python_executable
    )
    return [
        interpreter,
        '-m',
        'unittest',
        'discover',
        '-s',
        'tests',
        '-p',
        'test*.py',
        '-t',
        str(root),
        *extra_args,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if wants_help_flag(args):
        print(
            'Usage: python tools/run_repo_unittest_suite.py '
            '[UNITTEST_ARGS...]\n'
            '\n'
            'Runs the canonical repo-owned unittest discovery command:\n'
            "  python -m unittest discover -s tests -p 'test*.py' -t .\n"
            '\n'
            'Any extra args are forwarded to unittest discovery.'
        )
        return 0

    repo_root = ensure_repo_root()
    command = build_discover_command(repo_root=repo_root, extra_args=args)
    completed = subprocess.run(command, cwd=repo_root, check=False)
    return completed.returncode


if __name__ == '__main__':
    raise SystemExit(main())
