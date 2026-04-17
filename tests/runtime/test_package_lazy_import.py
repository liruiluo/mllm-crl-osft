from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestPackageLazyImport(unittest.TestCase):
    def test_import_continual_reasoning_gym_without_heavy_side_effects(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                (
                    'import continual_reasoning_gym; '
                    'print("ok"); '
                    'print("launch_loaded", '
                    '"continual_reasoning_gym.orchestration.launch" '
                    'in __import__("sys").modules)'
                ),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ok', result.stdout)
        self.assertIn('launch_loaded False', result.stdout)


if __name__ == '__main__':
    unittest.main()
