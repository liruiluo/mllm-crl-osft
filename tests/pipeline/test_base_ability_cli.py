from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / 'tools' / 'metrics' / 'compute_base_ability_metrics.py'


class BaseAbilityCliTest(unittest.TestCase):
    def test_compute_base_ability_metrics_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            input_path = tmp_root / 'base_ability.json'
            output_path = tmp_root / 'summary.json'
            input_path.write_text(
                json.dumps(
                    {
                        'scores': [0.6, 0.3],
                        'stage0_scores': [0.75, 0.5],
                        'forgetting': 0.175,
                    }
                ),
                encoding='utf-8',
            )
            completed = subprocess.run(
                [
                    'python3',
                    str(SCRIPT_PATH),
                    '--input',
                    str(input_path),
                    '--output',
                    str(output_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(output_path.is_file())
            summary = json.loads(output_path.read_text(encoding='utf-8'))
            self.assertAlmostEqual(summary['average_score'], 0.45)
            self.assertAlmostEqual(summary['average_stage0_score'], 0.625)
            self.assertAlmostEqual(summary['forgetting'], 0.175)
            self.assertIn('retention', summary)
            self.assertIn('average_score', completed.stdout)


if __name__ == '__main__':
    unittest.main()
