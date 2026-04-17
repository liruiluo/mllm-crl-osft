from __future__ import annotations

import sys
import unittest
from pathlib import Path

from tools.run_repo_unittest_suite import build_discover_command


class RepoUnittestSuiteScriptTest(unittest.TestCase):
    def test_build_discover_command_uses_tests_subtree(self) -> None:
        repo_root = Path('/tmp/crg')

        command = build_discover_command(
            repo_root=repo_root,
            python_executable='/usr/bin/python3',
            extra_args=('-q',),
        )

        self.assertEqual(
            command,
            [
                '/usr/bin/python3',
                '-m',
                'unittest',
                'discover',
                '-s',
                'tests',
                '-p',
                'test*.py',
                '-t',
                '/tmp/crg',
                '-q',
            ],
        )

    def test_default_python_executable_matches_runtime(self) -> None:
        command = build_discover_command(repo_root=Path('/tmp/crg'))

        self.assertEqual(command[0], sys.executable)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
