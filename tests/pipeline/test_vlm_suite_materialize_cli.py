from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmSuiteMaterializeCliTest(unittest.TestCase):
    def test_materialize_vlm_stage_payload_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_output = root / 'eval_output.jsonl'
            eval_output.write_text(
                '\n'.join(
                    json.dumps(row, ensure_ascii=False)
                    for row in [
                        {
                            'tag': 'Quantitative Reasoning',
                            'answer': 'A',
                            'extracted_answer': 'A',
                        },
                        {
                            'tag': 'Quantitative Reasoning',
                            'answer': 'A',
                            'extracted_answer': 'B',
                        },
                        {
                            'tag': 'Spatial Reasoning',
                            'answer': 'A',
                            'extracted_answer': 'A',
                        },
                        {
                            'tag': 'Spatial Reasoning',
                            'answer': 'A',
                            'extracted_answer': 'A',
                        },
                        {
                            'tag': 'Positional Reasoning',
                            'answer': 'A',
                            'extracted_answer': 'B',
                        },
                        {
                            'tag': 'Positional Reasoning',
                            'answer': 'A',
                            'extracted_answer': 'A',
                        },
                    ]
                ) + '\n',
                encoding='utf-8',
            )
            stage_payload = root / 'quantitative_stage.json'
            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/metrics/materialize_vlm_stage_payload.py'),
                    '--stage-id',
                    'quantitative_reasoning',
                    '--eval-output',
                    str(eval_output),
                    '--out',
                    str(stage_payload),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(stage_payload.read_text(encoding='utf-8'))
            self.assertAlmostEqual(payload['current_task_success'], 0.5)
            self.assertAlmostEqual(payload['seen_task_retention'], 0.5)
            self.assertAlmostEqual(payload['eval_overall_accuracy'], 4 / 6)
            self.assertEqual(
                payload['seen_task_scores'],
                {'quantitative_reasoning': 0.5},
            )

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

    def test_prepare_audit_and_materialize_vlm_suite_lane_clis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            (eval_root / 'evaluation').mkdir(parents=True, exist_ok=True)
            (eval_root / 'evaluation' / 'eval_model.py').write_text(
                '#!/usr/bin/env python3\n',
                encoding='utf-8',
            )
            lane_root = root / 'lane_outputs'
            manifest_path = root / 'vlm_suite_lane.json'

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/prepare/prepare_vlm_suite_lane.py'),
                    '--eval-root',
                    str(eval_root),
                    '--output-root',
                    str(lane_root),
                    '--manifest-out',
                    str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(
                manifest['stage_order'],
                [
                    'quantitative_reasoning',
                    'spatial_reasoning',
                    'positional_reasoning',
                ],
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/audit/audit_vlm_suite_lane.py'),
                    '--manifest',
                    str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            audit_payload = json.loads(result.stdout)
            self.assertFalse(audit_payload['materializable'])

            _write_eval_output(
                Path(manifest['stages'][0]['eval_output_path']),
                quantitative=0.75,
                spatial=0.25,
                positional=0.0,
            )
            _write_eval_output(
                Path(manifest['stages'][1]['eval_output_path']),
                quantitative=0.75,
                spatial=0.5,
                positional=0.25,
            )
            _write_eval_output(
                Path(manifest['stages'][2]['eval_output_path']),
                quantitative=0.75,
                spatial=0.5,
                positional=0.5,
            )

            result = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / 'tools/run/materialize_vlm_suite_lane.py'),
                    '--manifest',
                    str(manifest_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            family_result = json.loads(
                Path(manifest['family_result_path']).read_text(encoding='utf-8')
            )
            self.assertEqual(
                family_result['performance_matrix'],
                [
                    [0.75, None, None],
                    [0.75, 0.5, None],
                    [0.75, 0.5, 0.5],
                ],
            )


def _write_eval_output(
    output_path: Path,
    *,
    quantitative: float,
    spatial: float,
    positional: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    rows.extend(_build_tag_rows('Quantitative Reasoning', quantitative))
    rows.extend(_build_tag_rows('Spatial Reasoning', spatial))
    rows.extend(_build_tag_rows('Positional Reasoning', positional))
    output_path.write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n',
        encoding='utf-8',
    )


def _build_tag_rows(tag: str, accuracy: float) -> list[dict[str, str]]:
    correct = int(round(accuracy * 4))
    rows: list[dict[str, str]] = []
    for index in range(4):
        rows.append(
            {
                'tag': tag,
                'answer': 'A',
                'extracted_answer': 'A' if index < correct else 'B',
            }
        )
    return rows
