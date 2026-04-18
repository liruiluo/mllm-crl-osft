from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from continual_reasoning_gym.integration.vlm_suite_lane import (
    build_vlm_suite_lane_manifest,
    materialize_vlm_suite_lane,
    validate_vlm_suite_lane_manifest,
)


class VlmSuiteLaneTest(unittest.TestCase):
    def test_prepare_lane_manifest_uses_frozen_stage_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_eval_root(eval_root)
            output_root = root / 'vlm_lane'
            manifest = build_vlm_suite_lane_manifest(
                eval_root=eval_root,
                output_root=output_root,
            )
            self.assertEqual(
                manifest['stage_order'],
                [
                    'quantitative_reasoning',
                    'spatial_reasoning',
                    'positional_reasoning',
                ],
            )
            first_stage = manifest['stages'][0]
            self.assertTrue(first_stage['eval_script_path'].endswith('evaluation/eval_model.py'))
            self.assertTrue(
                first_stage['stage_payload_path'].endswith(
                    'stage_payloads/quantitative_reasoning.json'
                )
            )

    def test_materialize_lane_chains_seen_task_scores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_eval_root(eval_root)
            output_root = root / 'vlm_lane'
            manifest = build_vlm_suite_lane_manifest(
                eval_root=eval_root,
                output_root=output_root,
            )
            _write_eval_output(
                output_root / 'quantitative_reasoning' / 'eval_output.jsonl',
                quantitative=1.0,
                spatial=0.4,
                positional=0.25,
            )
            _write_eval_output(
                output_root / 'spatial_reasoning' / 'eval_output.jsonl',
                quantitative=0.8,
                spatial=0.6,
                positional=0.25,
            )
            _write_eval_output(
                output_root / 'positional_reasoning' / 'eval_output.jsonl',
                quantitative=0.8,
                spatial=0.6,
                positional=0.5,
            )
            result = materialize_vlm_suite_lane(manifest)
            stage_payloads = result['stage_payloads']
            self.assertEqual(
                stage_payloads[1]['seen_task_scores'],
                {
                    'quantitative_reasoning': 0.75,
                    'spatial_reasoning': 0.5,
                },
            )
            self.assertEqual(
                stage_payloads[2]['seen_task_scores'],
                {
                    'quantitative_reasoning': 0.75,
                    'spatial_reasoning': 0.5,
                    'positional_reasoning': 0.5,
                },
            )
            self.assertEqual(
                result['family_result']['performance_matrix'],
                [
                    [1.0, None, None],
                    [0.75, 0.5, None],
                    [0.75, 0.5, 0.5],
                ],
            )

    def test_validate_lane_manifest_reports_materializable_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_eval_root(eval_root)
            output_root = root / 'vlm_lane'
            manifest = build_vlm_suite_lane_manifest(
                eval_root=eval_root,
                output_root=output_root,
            )
            summary = validate_vlm_suite_lane_manifest(manifest)
            self.assertFalse(summary['materializable'])
            self.assertTrue(
                all(bool(stage['eval_script_exists']) for stage in summary['stages'])
            )
            self.assertTrue(
                all(not bool(stage['eval_output_exists']) for stage in summary['stages'])
            )


def _install_fake_vlm_eval_root(eval_root: Path) -> None:
    (eval_root / 'evaluation').mkdir(parents=True, exist_ok=True)
    (eval_root / 'evaluation' / 'eval_model.py').write_text(
        '#!/usr/bin/env python3\n',
        encoding='utf-8',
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
    rows.extend(
        _build_tag_rows('Quantitative Reasoning', quantitative)
    )
    rows.extend(
        _build_tag_rows('Spatial Reasoning', spatial)
    )
    rows.extend(
        _build_tag_rows('Positional Reasoning', positional)
    )
    output_path.write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n',
        encoding='utf-8',
    )


def _build_tag_rows(tag: str, accuracy: float) -> list[dict[str, str]]:
    correct = int(round(accuracy * 4))
    rows: list[dict[str, str]] = []
    for index in range(4):
        is_correct = index < correct
        rows.append(
            {
                'tag': tag,
                'answer': 'A',
                'extracted_answer': 'A' if is_correct else 'B',
            }
        )
    return rows
