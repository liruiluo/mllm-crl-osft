from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestTaskPackageLazyImport(unittest.TestCase):
    def test_import_reward_bridge_without_loading_task_runner(self):
        result = subprocess.run(
            [
                sys.executable,
                '-c',
                '; '.join(
                    [
                        (
                            'from continual_reasoning_gym.integration'
                            '.reward_bridge import compute_score'
                        ),
                        'print("reward_ok", callable(compute_score))',
                        (
                            'print("task_pkg_loaded", '
                            '"mllm_crl.task" in __import__("sys").modules)'
                        ),
                        (
                            'print("task_runner_loaded", '
                            '"mllm_crl.task.reasoning_gym.task_runner" '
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
        self.assertIn('reward_ok True', result.stdout)
        self.assertIn('task_pkg_loaded False', result.stdout)
        self.assertIn('task_runner_loaded False', result.stdout)


if __name__ == '__main__':
    unittest.main()
