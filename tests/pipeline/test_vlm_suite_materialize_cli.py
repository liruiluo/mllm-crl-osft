from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmSuiteMaterializeCliTest(unittest.TestCase):
    def test_materialize_vlm_family_result_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            stage_one = root / 'quantitative_stage.json'
            stage_two = root / 'spatial_stage.json'
            stage_one.write_text(
                json.dumps(
                    {
                        'suite_id': 'vlm',
                        'source_format': 'vlm_stage_end_v1',
                        'stage_id': 'quantitative_reasoning',
                        'current_task_success': 0.61,
                        'seen_task_retention': 0.61,
                        'eval_overall_accuracy': 0.6,
                        'seen_task_scores': {
                            'quantitative_reasoning': 0.61,
                        },
                        'category_scores': {
                            'Quantitative Reasoning': 0.61,
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding='utf-8',
            )
            stage_two.write_text(
                json.dumps(
                    {
                        'suite_id': 'vlm',
                        'source_format': 'vlm_stage_end_v1',
                        'stage_id': 'spatial_reasoning',
                        'current_task_success': 0.47,
                        'seen_task_retention': 0.54,
                        'eval_overall_accuracy': 0.49,
                        'seen_task_scores': {
                            'quantitative_reasoning': 0.61,
                            'spatial_reasoning': 0.47,
                        },
                        'category_scores': {
                            'Quantitative Reasoning': 0.61,
                            'Spatial Reasoning': 0.47,
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding='utf-8',
            )
            family_out = root / 'benchmark_result.json'
            summary_out = root / 'benchmark_summary.json'
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/metrics/materialize_vlm_family_result.py'),
                    '--stage-payload',
                    str(stage_one),
                    '--stage-payload',
                    str(stage_two),
                    '--out',
                    str(family_out),
                    '--summary-out',
                    str(summary_out),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            family_payload = json.loads(family_out.read_text(encoding='utf-8'))
            self.assertEqual(
                family_payload['task_names'],
                ['quantitative_reasoning', 'spatial_reasoning'],
            )
            self.assertEqual(
                family_payload['performance_matrix'],
                [
                    [0.61, None],
                    [0.61, 0.47],
                ],
            )
            summary_payload = json.loads(summary_out.read_text(encoding='utf-8'))
            self.assertAlmostEqual(summary_payload['CurrentTaskSuccessAvg'], 0.54)
            self.assertAlmostEqual(summary_payload['SeenTaskRetentionAvg'], 0.575)
            self.assertAlmostEqual(summary_payload['EvalOverallAccuracyAvg'], 0.545)
