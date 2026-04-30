from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continual_reasoning_gym.integration.vlm_verl_dataset import (
    convert_visulogic_record_to_verl_row,
    prepare_visulogic_verl_dataset,
    split_verl_rows,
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
                sample_record('00000', 'D'),
                image_root=image_root,
                row_index=7,
            )
        self.assertEqual(row['data_source'], 'visulogic')
        self.assertEqual(row['ability'], 'vlm_logic')
        self.assertEqual(row['reward_model']['ground_truth'], 'D')
        self.assertEqual(row['extra_info']['index'], 7)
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


def sample_record(row_id: str, answer: str) -> dict[str, object]:
    return {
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


if __name__ == '__main__':
    unittest.main()
