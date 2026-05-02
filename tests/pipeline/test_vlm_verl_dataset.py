from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continual_reasoning_gym.integration.vlm_verl_dataset import (
    convert_visulogic_record_to_verl_row,
    materialize_tagged_visulogic_train_jsonl,
    prepare_visulogic_verl_dataset,
    split_verl_rows,
)
from continual_reasoning_gym.integration.visulogic_train_tagging import (
    classify_visulogic_train_solution,
    draft_visulogic_train_tag_map,
)
from continual_reasoning_gym.integration.vlm_verl_reward import (
    compute_score,
    extract_choice,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class VlmVerlDatasetTest(unittest.TestCase):
    def test_convert_visulogic_record_to_verl_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            image_root = Path(tmpdir) / 'images'
            image_root.mkdir()
            (image_root / '00000.png').write_bytes(b'png')
            row = convert_visulogic_record_to_verl_row(
                sample_record('00000', 'D', tag='Quantitative Reasoning'),
                image_root=image_root,
                row_index=7,
            )
        self.assertEqual(row['data_source'], 'visulogic')
        self.assertEqual(row['ability'], 'vlm_logic')
        self.assertEqual(row['reward_model']['ground_truth'], 'D')
        self.assertEqual(row['extra_info']['index'], 7)
        self.assertEqual(row['extra_info']['tag'], 'Quantitative Reasoning')
        self.assertEqual(row['extra_info']['task_id'], 'quantitative_reasoning')
        self.assertTrue(row['prompt'][0]['content'].startswith('<image>\n'))
        self.assertIn('Choose the best option', row['prompt'][0]['content'])
        self.assertTrue(row['images'][0]['image'].startswith('file://'))

    def test_split_verl_rows_keeps_val_row_for_small_dataset(self) -> None:
        rows = [
            {
                'prompt': [{'role': 'user', 'content': str(index)}],
                'extra_info': {'index': index},
            }
            for index in range(3)
        ]
        train_rows, val_rows = split_verl_rows(
            rows,
            val_ratio=0.02,
            seed=20260430,
        )
        self.assertEqual(len(train_rows), 2)
        self.assertEqual(len(val_rows), 1)
        self.assertEqual(val_rows[0]['extra_info']['split'], 'val')

    def test_prepare_visulogic_verl_dataset_with_stub_writer(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_root = root / 'images'
            image_root.mkdir()
            input_jsonl = root / 'visulogic_train_qwen.jsonl'
            records = []
            for index, answer in enumerate(('A', 'B', 'C')):
                row_id = f'{index:05d}'
                (image_root / f'{row_id}.png').write_bytes(b'png')
                records.append(sample_record(row_id, answer))
            input_jsonl.write_text(
                ''.join(json.dumps(row) + '\n' for row in records),
                encoding='utf-8',
            )
            calls = []

            def fake_writer(rows, path):
                calls.append((len(rows), path.name))
                path.write_text(json.dumps(rows), encoding='utf-8')

            result = prepare_visulogic_verl_dataset(
                input_jsonl=input_jsonl,
                image_root=image_root,
                out_dir=root / 'out',
                val_ratio=0.34,
                seed=1,
                parquet_writer=fake_writer,
            )
            manifest = json.loads(
                result.manifest_path.read_text(encoding='utf-8')
            )
        self.assertEqual(result.total_count, 3)
        self.assertEqual(result.train_count, 2)
        self.assertEqual(result.val_count, 1)
        self.assertEqual(calls, [(2, 'train.parquet'), (1, 'val.parquet')])
        self.assertEqual(manifest['framework'], 'verl')
        self.assertEqual(manifest['taxonomy'], 'VLM vanilla-multitask')

    def test_prepare_visulogic_verl_dataset_filters_tagged_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_root = root / 'images'
            image_root.mkdir()
            input_jsonl = root / 'tagged_visulogic.jsonl'
            records = [
                {
                    'id': '00000',
                    'image_path': 'images/00000.png',
                    'question': 'Question 0?\nA: A\nB: B\nC: C\nD: D',
                    'label': 'A',
                    'tag': 'Quantitative Reasoning',
                },
                sample_record('00001', 'B', tag='Spatial Reasoning'),
                sample_record('00002', 'C', tag='Quantitative Reasoning'),
            ]
            for record in records:
                image_path = record.get('image_path') or f"images/{record['id']}.png"
                (image_root / Path(str(image_path)).name).write_bytes(b'png')
            input_jsonl.write_text(
                ''.join(json.dumps(row) + '\n' for row in records),
                encoding='utf-8',
            )

            def fake_writer(rows, path):
                path.write_text(json.dumps(rows), encoding='utf-8')

            result = prepare_visulogic_verl_dataset(
                input_jsonl=input_jsonl,
                image_root=image_root,
                out_dir=root / 'out',
                val_size=1,
                include_tags=['Quantitative Reasoning'],
                taxonomy='VLM vanilla-singletask',
                parquet_writer=fake_writer,
            )
            manifest = json.loads(
                result.manifest_path.read_text(encoding='utf-8')
            )
            train_rows = json.loads(result.train_path.read_text(encoding='utf-8'))
            val_rows = json.loads(result.val_path.read_text(encoding='utf-8'))
        self.assertEqual(result.total_count, 2)
        self.assertEqual(manifest['taxonomy'], 'VLM vanilla-singletask')
        self.assertEqual(manifest['include_tags'], ['Quantitative Reasoning'])
        self.assertEqual(manifest['tag_counts'], {'Quantitative Reasoning': 2})
        self.assertTrue(train_rows or val_rows)
        self.assertTrue(
            all(
                row['extra_info']['tag'] == 'Quantitative Reasoning'
                for row in train_rows + val_rows
            )
        )

    def test_prepare_visulogic_verl_dataset_reports_untagged_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_root = root / 'images'
            image_root.mkdir()
            (image_root / '00000.png').write_bytes(b'png')
            input_jsonl = root / 'untagged.jsonl'
            input_jsonl.write_text(
                json.dumps(sample_record('00000', 'A')) + '\n',
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, '<untagged>'):
                prepare_visulogic_verl_dataset(
                    input_jsonl=input_jsonl,
                    image_root=image_root,
                    out_dir=root / 'out',
                    include_tags=['Quantitative Reasoning'],
                    parquet_writer=lambda rows, path: path.write_text('[]'),
                )


    def test_materialize_tagged_visulogic_train_from_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_jsonl = root / 'visulogic_train_qwen.jsonl'
            tag_map = root / 'tags.jsonl'
            out_jsonl = root / 'visulogic_train_qwen_tagged.jsonl'
            input_jsonl.write_text(
                ''.join(
                    json.dumps(sample_record(row_id, answer)) + '\n'
                    for row_id, answer in [('00000', 'A'), ('00001', 'B')]
                ),
                encoding='utf-8',
            )
            tag_map.write_text(
                ''.join(
                    json.dumps(row) + '\n'
                    for row in [
                        {'id': '00000', 'tag': 'Quantitative Reasoning'},
                        {'id': '00001', 'tag': 'Spatial Reasoning'},
                    ]
                ),
                encoding='utf-8',
            )
            result = materialize_tagged_visulogic_train_jsonl(
                input_jsonl=input_jsonl,
                out_jsonl=out_jsonl,
                tag_map_path=tag_map,
            )
            records = [
                json.loads(line)
                for line in out_jsonl.read_text(encoding='utf-8').splitlines()
            ]
            manifest = json.loads(
                result.manifest_path.read_text(encoding='utf-8')
            )
        self.assertEqual(result.total_count, 2)
        self.assertEqual(result.missing_count, 0)
        self.assertEqual(records[0]['tag'], 'Quantitative Reasoning')
        self.assertEqual(records[1]['tag'], 'Spatial Reasoning')
        self.assertTrue(manifest['safe_for_full_vlm_crl_or_singletask'])

    def test_materialize_tagged_train_propagates_tag_source_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_jsonl = root / 'visulogic_train_qwen.jsonl'
            tag_map = root / 'tags.jsonl'
            out_jsonl = root / 'visulogic_train_qwen_tagged.jsonl'
            input_jsonl.write_text(
                json.dumps(sample_record('00000', 'A')) + '\n',
                encoding='utf-8',
            )
            tag_map.write_text(
                json.dumps({'id': '00000', 'tag': 'Quantitative Reasoning'}) + '\n',
                encoding='utf-8',
            )
            tag_map.with_suffix('.manifest.json').write_text(
                json.dumps(
                    {
                        'source_kind': 'train_solution_keyword_heuristic_v1',
                        'official_row_level_labels': False,
                        'uses_eval_or_staged_labels': False,
                        'heuristic_tags_require_result_reporting': True,
                    }
                ),
                encoding='utf-8',
            )
            result = materialize_tagged_visulogic_train_jsonl(
                input_jsonl=input_jsonl,
                out_jsonl=out_jsonl,
                tag_map_path=tag_map,
            )
            manifest = json.loads(
                result.manifest_path.read_text(encoding='utf-8')
            )
        self.assertEqual(
            manifest['tag_source_kind'],
            'train_solution_keyword_heuristic_v1',
        )
        self.assertFalse(manifest['official_row_level_labels'])
        self.assertFalse(manifest['uses_eval_or_staged_labels'])
        self.assertTrue(manifest['heuristic_tags_require_result_reporting'])
        self.assertTrue(manifest['safe_for_full_vlm_crl_or_singletask'])

    def test_materialize_tagged_visulogic_train_refuses_partial_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_jsonl = root / 'visulogic_train_qwen.jsonl'
            tag_map = root / 'tags.json'
            out_jsonl = root / 'visulogic_train_qwen_tagged.jsonl'
            input_jsonl.write_text(
                ''.join(
                    json.dumps(sample_record(row_id, answer)) + '\n'
                    for row_id, answer in [('00000', 'A'), ('00001', 'B')]
                ),
                encoding='utf-8',
            )
            tag_map.write_text(
                json.dumps({'00000': 'Quantitative Reasoning'}),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                materialize_tagged_visulogic_train_jsonl(
                    input_jsonl=input_jsonl,
                    out_jsonl=out_jsonl,
                    tag_map_path=tag_map,
                )
            self.assertFalse(out_jsonl.exists())

    def test_materialize_tagged_train_cli_self_test(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / 'tools/prepare/materialize_visulogic_tagged_train.py'),
                '--self-test',
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload['passed'])

    def test_train_solution_tagging_classifies_first_wave_tags(self) -> None:
        cases = [
            (
                {
                    'id': '00000',
                    'question': 'Choose the next figure.',
                    'solution': (
                        'Count the number of sides; the numerical pattern '
                        'increases by one.'
                    ),
                },
                'Quantitative Reasoning',
            ),
            (
                {
                    'id': '00001',
                    'question': 'Which option is the net of the cube?',
                    'solution': 'This is spatial reconstruction of a 3D polyhedron.',
                },
                'Spatial Reasoning',
            ),
            (
                {
                    'id': '00002',
                    'question': 'Choose the next figure.',
                    'solution': 'The element moves clockwise to the next position.',
                },
                'Positional Reasoning',
            ),
        ]
        for record, expected_tag in cases:
            with self.subTest(record=record['id']):
                result = classify_visulogic_train_solution(record)
                self.assertEqual(result.tag, expected_tag)
                self.assertEqual(result.source_kind, 'train_solution_keyword_heuristic_v1')

    def test_draft_visulogic_train_tag_map_covers_train_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train_jsonl = root / 'visulogic_train_qwen.jsonl'
            solution_jsonl = root / 'visulogic_train_solution.jsonl'
            out_jsonl = root / 'tag_map.jsonl'
            train_jsonl.write_text(
                ''.join(
                    json.dumps({'id': row_id, 'answer': answer}) + '\n'
                    for row_id, answer in [('00000', 'A'), ('00001', 'B')]
                ),
                encoding='utf-8',
            )
            solution_jsonl.write_text(
                ''.join(
                    json.dumps(row) + '\n'
                    for row in [
                        {
                            'id': '00000',
                            'question': 'Choose the next figure.',
                            'answer': 'A',
                            'solution': 'Count the number of elements.',
                        },
                        {
                            'id': '00001',
                            'question': 'Which net folds into the cube?',
                            'answer': 'B',
                            'solution': 'This is spatial reconstruction of a 3D cube.',
                        },
                    ]
                ),
                encoding='utf-8',
            )
            result = draft_visulogic_train_tag_map(
                solution_jsonl=solution_jsonl,
                train_jsonl=train_jsonl,
                out_jsonl=out_jsonl,
            )
            records = [
                json.loads(line)
                for line in out_jsonl.read_text(encoding='utf-8').splitlines()
            ]
            manifest = json.loads(result.manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(result.unique_id_count, 2)
        self.assertEqual([record['id'] for record in records], ['00000', '00001'])
        self.assertEqual(records[0]['tag'], 'Quantitative Reasoning')
        self.assertEqual(records[1]['tag'], 'Spatial Reasoning')
        self.assertTrue(manifest['safe_from_eval_leakage'])
        self.assertFalse(manifest['official_row_level_labels'])

    def test_train_tag_map_cli_self_test(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / 'tools/prepare/draft_visulogic_train_tag_map.py'),
                '--self-test',
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload['passed'])

    def test_reward_extracts_choice_and_scores(self) -> None:
        self.assertEqual(extract_choice('<answer>D</answer>'), 'D')
        self.assertEqual(extract_choice('The final answer is C.'), 'C')
        self.assertEqual(
            compute_score(solution_str='<answer>D</answer>', ground_truth='D'),
            1.0,
        )
        self.assertEqual(
            compute_score(solution_str='<answer>A</answer>', ground_truth='D'),
            0.2,
        )
        self.assertEqual(
            compute_score(solution_str='The answer is B.', ground_truth='B'),
            0.8,
        )

    def test_vlm_verl_runner_prints_verl_command(self) -> None:
        result = subprocess.run(
            [
                'bash',
                str(
                    REPO_ROOT
                    / 'example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8gpu.sh'
                ),
                '--print-command',
            ],
            cwd=REPO_ROOT,
            env={
                'PATH': '/usr/bin:/bin',
                'CRG_ROOT': '/workspace/code/continual-reasoning-gym',
                'VERL_ROOT': '/workspace/code/verl',
                'RUN_TAG': 'unit',
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('python3" -m verl.trainer.main_ppo', result.stdout)
        self.assertIn('trainer.n_gpus_per_node=8', result.stdout)
        self.assertIn('custom_reward_function.name=compute_score', result.stdout)
        self.assertNotIn('openrlhf.cli.train_ppo_ray', result.stdout)

    def test_vlm_verl_runner_smoke_command_uses_tiny_overrides(self) -> None:
        result = subprocess.run(
            [
                'bash',
                str(
                    REPO_ROOT
                    / 'example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8gpu.sh'
                ),
                '--smoke',
                '--print-command',
            ],
            cwd=REPO_ROOT,
            env={
                'PATH': '/usr/bin:/bin',
                'CRG_ROOT': '/workspace/code/continual-reasoning-gym',
                'VERL_ROOT': '/workspace/code/verl',
                'RUN_TAG': 'smoke-unit',
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('data.train_batch_size=8', result.stdout)
        self.assertIn('actor_rollout_ref.rollout.n=2', result.stdout)
        self.assertIn('trainer.total_training_steps=1', result.stdout)


    def test_vlm_verl_npu_runner_prints_npu_command(self) -> None:
        result = subprocess.run(
            [
                'bash',
                str(
                    REPO_ROOT
                    / 'example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8npu.sh'
                ),
                '--smoke',
                '--print-command',
            ],
            cwd=REPO_ROOT,
            env={
                'PATH': '/usr/bin:/bin',
                'WORKSPACE_ROOT': '/root/Downloads/projects/crl-benchmark-workspace',
                'CRG_ROOT': '/root/Downloads/projects/crl-benchmark-workspace/continual-reasoning-gym',
                'VERL_ROOT': '/root/Downloads/projects/crl-benchmark-workspace/verl',
                'PYTHON_BIN': 'python3',
                'RUN_TAG': 'npu-unit',
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('trainer.device=npu', result.stdout)
        self.assertIn('ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"', result.stdout)
        self.assertIn('python3" -m verl.trainer.main_ppo', result.stdout)
        self.assertIn('trainer.n_gpus_per_node=8', result.stdout)
        self.assertIn('trainer.total_training_steps=1', result.stdout)
        self.assertNotIn('openrlhf.cli.train_ppo_ray', result.stdout)

    def test_vlm_verl_npu_runner_accepts_prepared_data_and_source_aliases(self) -> None:
        result = subprocess.run(
            [
                'bash',
                str(
                    REPO_ROOT
                    / 'example_scripts/vlm/run_visulogic_verl_vanilla_multitask_8npu.sh'
                ),
                '--source-jsonl',
                '/tmp/custom-tagged.jsonl',
                '--total-steps',
                '80',
                '--no-prepare-data',
                '--print-command',
            ],
            cwd=REPO_ROOT,
            env={
                'PATH': '/usr/bin:/bin',
                'WORKSPACE_ROOT': '/root/Downloads/projects/crl-benchmark-workspace',
                'CRG_ROOT': '/root/Downloads/projects/crl-benchmark-workspace/continual-reasoning-gym',
                'VERL_ROOT': '/root/Downloads/projects/crl-benchmark-workspace/verl',
                'PYTHON_BIN': 'python3',
                'RUN_TAG': 'npu-unit',
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('VisuLogic source JSONL: "/tmp/custom-tagged.jsonl"', result.stdout)
        self.assertIn('trainer.total_training_steps=80', result.stdout)

    def test_vlm_verl_singletask_runner_prints_tagged_command(self) -> None:
        result = subprocess.run(
            [
                'bash',
                str(
                    REPO_ROOT
                    / 'example_scripts/vlm/run_visulogic_verl_vanilla_singletask_8npu.sh'
                ),
                '--print-command',
            ],
            cwd=REPO_ROOT,
            env={
                'PATH': '/usr/bin:/bin',
                'WORKSPACE_ROOT': '/root/Downloads/projects/crl-benchmark-workspace',
                'CRG_ROOT': '/root/Downloads/projects/crl-benchmark-workspace/continual-reasoning-gym',
                'VERL_ROOT': '/root/Downloads/projects/crl-benchmark-workspace/verl',
                'PYTHON_BIN': 'python3',
                'RUN_TAG': 'singletask-unit',
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('trainer.experiment_name=vlm_vanilla_singletask_', result.stdout)
        self.assertIn('trainer.n_gpus_per_node=8', result.stdout)
        self.assertIn('trainer.device=npu', result.stdout)
        self.assertIn('trainer.total_epochs=999', result.stdout)
        self.assertIn(
            'external-data/VisuLogic-Train/derived/visulogic_train_qwen_tagged_heuristic_v1.jsonl',
            result.stdout,
        )

    def test_vlm_verl_crl_runner_prints_resume_chain(self) -> None:
        result = subprocess.run(
            [
                'bash',
                str(
                    REPO_ROOT
                    / 'example_scripts/vlm/run_visulogic_verl_vanilla_crl_8gpu.sh'
                ),
                '--run-tag',
                'crl-unit',
                '--steps-per-stage',
                '2',
                '--print-command',
            ],
            cwd=REPO_ROOT,
            env={
                'PATH': '/usr/bin:/bin',
                'CRG_ROOT': '/workspace/code/continual-reasoning-gym',
                'VERL_ROOT': '/workspace/code/verl',
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('vlm_vanilla_crl_stage1_quantitative_reasoning_verl', result.stdout)
        self.assertIn('trainer.total_training_steps=2', result.stdout)
        self.assertIn('trainer.resume_mode=disable', result.stdout)
        self.assertIn('trainer.total_training_steps=4', result.stdout)
        self.assertIn('trainer.resume_mode=resume_path', result.stdout)
        self.assertIn('stage_1_quantitative_reasoning/results/qwen2_5vl7b_crl-unit/global_step_2', result.stdout)
        self.assertIn('stage_2_spatial_reasoning/results/qwen2_5vl7b_crl-unit/global_step_4', result.stdout)
        self.assertIn('trainer.total_training_steps=6', result.stdout)
        self.assertIn('stage_1_quantitative_reasoning/tiktoken_cache', result.stdout)
        self.assertIn(
            'external-data/VisuLogic-Train/derived/visulogic_train_qwen_tagged_heuristic_v1.jsonl',
            result.stdout,
        )

    def test_prepare_cli_self_test(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / 'tools/prepare/prepare_visulogic_verl_dataset.py'),
                '--self-test',
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload['passed'])


def sample_record(row_id: str, answer: str, tag: str | None = None) -> dict[str, object]:
    record = {
        'id': row_id,
        'question': 'Choose the best option.\nA: A\nB: B\nC: C\nD: D',
        'answer': answer,
        'message': json.dumps(
            [
                {
                    'role': 'user',
                    'content': [
                        {'type': 'image', 'image': f'images/{row_id}.png'},
                        {'type': 'text', 'text': 'Choose the best option.'},
                    ],
                }
            ]
        ),
    }
    if tag is not None:
        record['tag'] = tag
    return record


if __name__ == '__main__':
    unittest.main()
