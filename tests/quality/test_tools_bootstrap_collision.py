from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ToolsBootstrapCollisionTest(unittest.TestCase):
    def test_direct_tool_help_survives_conflicting_tools_package(
        self,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        script_paths = (
            repo_root / 'tools' / 'run_repo_unittest_suite.py',
            repo_root / 'tools' / 'prepare' / 'prepare_canonical500_matrix.py',
            repo_root / 'tools' / 'audit' / 'audit_canonical500_matrix.py',
            repo_root / 'tools' / 'eval' / 'evaluate_checkpoint_cl.py',
            repo_root / 'tools' / 'metrics' / 'build_external_base_ability_payload.py',
            repo_root / 'tools' / 'run' / 'train_method_adapter.py',
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_root = Path(tmpdir)
            conflicting_tools = temp_root / 'tools'
            conflicting_tools.mkdir(parents=True, exist_ok=True)
            (conflicting_tools / '__init__.py').write_text(
                '# conflicting package for bootstrap collision regression\n',
                encoding='utf-8',
            )

            env = {**os.environ, 'PYTHONPATH': str(temp_root)}
            for script_path in script_paths:
                completed = subprocess.run(
                    [sys.executable, str(script_path), '--help'],
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    completed.returncode,
                    0,
                    msg=(
                        f'{script_path.name} failed with conflicting '
                        f'tools package\\nSTDOUT:\\n{completed.stdout}'
                        f'\\nSTDERR:\\n{completed.stderr}'
                    ),
                )


if __name__ == '__main__':
    unittest.main()
