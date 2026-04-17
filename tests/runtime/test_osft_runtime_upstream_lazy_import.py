from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestOSFTRuntimeUpstreamLazyImport(unittest.TestCase):
    def test_import_upstream_without_omegaconf(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                '; '.join(
                    [
                        'import importlib',
                        (
                            'module = importlib.import_module('
                            '"continual_reasoning_gym.core.adapters.osft.upstream"'
                            ')'
                        ),
                        (
                            'print("sanitize_loaded", '
                            'callable(module.sanitize_hf_model_config))'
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
        self.assertIn('sanitize_loaded True', result.stdout)

    def test_sanitize_dict_without_omegaconf(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                '; '.join(
                    [
                        'import importlib',
                        (
                            'module = importlib.import_module('
                            '"continual_reasoning_gym.core.adapters.osft.upstream"'
                            ')'
                        ),
                        (
                            'print(module.sanitize_hf_model_config('
                            '{"keep": 1, "osft": {"enabled": True}}))'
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
        self.assertIn("{'keep': 1}", result.stdout)


if __name__ == '__main__':
    unittest.main()
