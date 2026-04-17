from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestOptimPackageLazyImport(unittest.TestCase):
    def test_import_package_without_loading_muon(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                '; '.join(
                    [
                        'import importlib',
                        (
                            'module = importlib.import_module('
                            '"continual_reasoning_gym.core.mechanisms.optim"'
                            ')'
                        ),
                        'print("optim_ok", module.__name__)',
                        (
                            'print("muon_loaded", '
                            '"continual_reasoning_gym.core.mechanisms.optim.muon" '
                            'in __import__("sys").modules)'
                        ),
                    ]
                ),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('optim_ok continual_reasoning_gym.core.mechanisms.optim', result.stdout)
        self.assertIn('muon_loaded False', result.stdout)


if __name__ == '__main__':
    unittest.main()
