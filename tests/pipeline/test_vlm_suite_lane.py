from __future__ import annotations

import json
import tempfile
from pathlib import Path
import unittest

from continual_reasoning_gym.integration.vlm_suite_lane import (
    build_vlm_suite_lane_manifest,
    materialize_vlm_suite_lane,
    prepare_vlm_suite_stage_inputs,
    run_vlm_suite_external_eval_lane,
    run_vlm_suite_external_eval_stage,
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
            self.assertTrue(first_stage['eval_input_path'].endswith('quantitative_reasoning/data.jsonl'))
            self.assertTrue(first_stage['eval_log_path'].endswith('quantitative_reasoning/generation.log'))
            self.assertTrue(
                first_stage['stage_payload_path'].endswith(
                    'stage_payloads/quantitative_reasoning.json'
                )
            )

    def test_prepare_stage_inputs_writes_cumulative_stage_data_and_images_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_eval_root(eval_root)
            output_root = root / 'vlm_lane'
            manifest = build_vlm_suite_lane_manifest(
                eval_root=eval_root,
                output_root=output_root,
            )
            source_root = root / 'visulogic_benchmark'
            source_images_dir = source_root / 'images'
            source_images_dir.mkdir(parents=True, exist_ok=True)
            for index in range(8):
                (source_images_dir / f'{index:05d}.png').write_text(
                    'fake-image',
                    encoding='utf-8',
                )
            source_data_path = source_root / 'data.jsonl'
            source_rows: list[dict[str, str]] = []
            source_rows.extend(_build_tag_rows('Quantitative Reasoning', 0.75))
            source_rows.extend(_build_tag_rows('Spatial Reasoning', 0.5))
            source_rows.extend(_build_tag_rows('Positional Reasoning', 0.25))
            source_data_path.write_text(
                '\n'.join(json.dumps(row, ensure_ascii=False) for row in source_rows) + '\n',
                encoding='utf-8',
            )

            result = prepare_vlm_suite_stage_inputs(
                manifest,
                source_data_path=source_data_path,
            )
            self.assertEqual(
                [stage['stage_id'] for stage in result['prepared_stages']],
                [
                    'quantitative_reasoning',
                    'spatial_reasoning',
                    'positional_reasoning',
                ],
            )
            self.assertEqual(result['prepared_stages'][0]['sample_count'], 4)
            self.assertEqual(result['prepared_stages'][1]['sample_count'], 8)
            self.assertEqual(result['prepared_stages'][2]['sample_count'], 12)
            first_stage = manifest['stages'][0]
            images_link = Path(first_stage['artifact_root']) / 'images'
            self.assertTrue(images_link.is_symlink())
            self.assertEqual(images_link.resolve(), source_images_dir.resolve())
            stage_rows = [
                json.loads(line)
                for line in Path(first_stage['eval_input_path']).read_text(
                    encoding='utf-8'
                ).splitlines()
                if line.strip()
            ]
            self.assertEqual({row['tag'] for row in stage_rows}, {'Quantitative Reasoning'})
            self.assertTrue(all('answer' in row for row in stage_rows))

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

    def test_run_external_eval_stage_captures_stdout_and_output_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_eval_root(eval_root, mode='emit_eval_output')
            output_root = root / 'vlm_lane'
            manifest = build_vlm_suite_lane_manifest(
                eval_root=eval_root,
                output_root=output_root,
            )
            stage = manifest['stages'][0]
            _install_stage_images_dir(Path(stage['artifact_root']))
            _write_eval_input(
                Path(stage['eval_input_path']),
                tag='Quantitative Reasoning',
                accuracy=0.75,
            )
            result = run_vlm_suite_external_eval_stage(
                manifest,
                stage_id='quantitative_reasoning',
                model_path='dummy-model',
            )
            eval_log_path = Path(result['eval_log_path'])
            self.assertTrue(eval_log_path.is_file())
            self.assertIn('overall=75.0', eval_log_path.read_text(encoding='utf-8'))
            eval_output_path = Path(result['eval_output_path'])
            self.assertTrue(eval_output_path.is_file())
            rows = [
                json.loads(line)
                for line in eval_output_path.read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]['tag'], 'Quantitative Reasoning')

    def test_validate_lane_manifest_reports_staged_inputs_and_clean_runnable_slots(self) -> None:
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
            self.assertFalse(summary['runnable'])
            self.assertFalse(summary['materializable'])
            self.assertTrue(
                all(bool(stage['eval_script_exists']) for stage in summary['stages'])
            )
            self.assertTrue(
                all(not bool(stage['eval_input_exists']) for stage in summary['stages'])
            )
            self.assertTrue(
                all(not bool(stage['stage_images_ready']) for stage in summary['stages'])
            )

    def test_run_external_eval_lane_runs_all_stages_and_materializes_family_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            eval_root = root / 'VisuLogic-Eval'
            _install_fake_vlm_eval_root(eval_root, mode='emit_eval_output')
            output_root = root / 'vlm_lane'
            manifest = build_vlm_suite_lane_manifest(
                eval_root=eval_root,
                output_root=output_root,
            )
            for stage in manifest['stages']:
                _install_stage_images_dir(Path(stage['artifact_root']))
            _write_multi_tag_eval_input(
                Path(manifest['stages'][0]['eval_input_path']),
                {'Quantitative Reasoning': 0.75},
            )
            _write_multi_tag_eval_input(
                Path(manifest['stages'][1]['eval_input_path']),
                {'Quantitative Reasoning': 0.5, 'Spatial Reasoning': 0.5},
            )
            _write_multi_tag_eval_input(
                Path(manifest['stages'][2]['eval_input_path']),
                {
                    'Quantitative Reasoning': 0.5,
                    'Spatial Reasoning': 0.5,
                    'Positional Reasoning': 0.5,
                },
            )
            result = run_vlm_suite_external_eval_lane(
                manifest,
                model_path='dummy-model',
            )
            self.assertTrue(result['materialized'])
            self.assertEqual(
                [stage['stage_id'] for stage in result['executed_stages']],
                ['quantitative_reasoning', 'spatial_reasoning', 'positional_reasoning'],
            )
            family_result = json.loads(
                Path(str(manifest['family_result_path'])).read_text(encoding='utf-8')
            )
            self.assertEqual(
                family_result['performance_matrix'],
                [
                    [0.75, None, None],
                    [0.5, 0.5, None],
                    [0.5, 0.5, 0.5],
                ],
            )


def _install_fake_vlm_eval_root(
    eval_root: Path,
    *,
    mode: str = 'placeholder',
) -> None:
    evaluation_dir = eval_root / 'evaluation'
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    if mode == 'emit_eval_output':
        script = '''#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument("--input_file", required=True)
parser.add_argument("--output_file", required=True)
parser.add_argument("--model_path", required=True)
parser.add_argument("--api_key", default="")
parser.add_argument("--judge_api_key", default="")
parser.add_argument("--base_url", default="")
parser.add_argument("--judge_base_url", default="")
parser.add_argument("--user_prompt", default="")
parser.add_argument("--judge_model_name", default="")
args = parser.parse_args()
rows = [json.loads(line) for line in Path(args.input_file).read_text(encoding="utf-8").splitlines() if line.strip()]
Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
with Path(args.output_file).open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\\n")
correct = sum(1 for row in rows if str(row["answer"]).lower() == str(row["extracted_answer"]).lower())
acc = round((correct / len(rows)) * 100, 1) if rows else 0.0
print(f"overall={acc}")
'''
    else:
        script = '#!/usr/bin/env python3\n'
    (evaluation_dir / 'eval_model.py').write_text(script, encoding='utf-8')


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


def _write_eval_input(input_path: Path, *, tag: str, accuracy: float) -> None:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    rows = _build_tag_rows(tag, accuracy)
    input_path.write_text(
        '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n',
        encoding='utf-8',
    )


def _write_multi_tag_eval_input(input_path: Path, tag_scores: dict[str, float]) -> None:
    input_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for tag, accuracy in tag_scores.items():
        rows.extend(_build_tag_rows(tag, accuracy))
    input_path.write_text(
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
                'image_path': f'images/{index:05d}.png',
                'question': 'q',
            }
        )
    return rows


def _install_stage_images_dir(artifact_root: Path) -> None:
    images_dir = artifact_root / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
