from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / 'tools' / 'metrics' / 'normalize_external_base_ability.py'


class NormalizeExternalBaseAbilityCliTest(unittest.TestCase):
    def test_normalize_external_base_ability_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            input_path = tmp_root / 'external_scores.json'
            output_path = tmp_root / 'normalized.json'
            input_path.write_text(
                json.dumps(
                    {
                        'source_family': 'external_generic',
                        'probe_set': 'rls_razor',
                        'current_scores': {
                            'gsm8k': 0.73,
                            'mmlu_pro': 0.36,
                            'bbh': 0.41,
                            'gpqa_diamond': 0.28,
                        },
                        'stage0_scores': {
                            'gsm8k': 0.78,
                            'mmlu': 0.4,
                            'bbh': 0.45,
                            'gpqa': 0.3,
                        },
                        'forgetting': 0.0375,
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
                    '--suites',
                    'gsm8k',
                    'mmlu',
                    'bbh',
                    'gpqa',
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(output_path.read_text(encoding='utf-8'))
            self.assertEqual(
                payload['suite_ids'],
                ['gsm8k', 'mmlu', 'bbh', 'gpqa'],
            )
            self.assertEqual(payload['source_family'], 'external_generic')
            self.assertEqual(payload['probe_set'], 'rls_razor')
            self.assertEqual(payload['scores'], [0.73, 0.36, 0.41, 0.28])
            self.assertEqual(payload['stage0_scores'], [0.78, 0.4, 0.45, 0.3])
            self.assertAlmostEqual(
                payload['summary']['average_score'],
                (0.73 + 0.36 + 0.41 + 0.28) / 4,
            )
            self.assertIn('suite_ids', completed.stdout)


if __name__ == '__main__':
    unittest.main()
