from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    from omegaconf import OmegaConf
except ModuleNotFoundError:  # pragma: no cover - optional in local envs
    OmegaConf = None

from continual_reasoning_gym.core.adapters.prompt_replay.eval_support import (
    disable_prompt_replay_sampler_for_eval,
    wrap_prompt_replay_eval_dataset,
)
from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)
from continual_reasoning_gym.core.mechanisms.replay.prompt_replay import (
    PromptReplayDataset,
    PromptReplayPayload,
    PromptReplaySampler,
    build_prompt_key,
)


class FakeBatch:
    def __init__(self, scores, rows, *, uids=None):
        size = len(scores)
        if uids is None:
            uids = [f'u{i}' for i in range(size)]
        self.batch = {'acc': list(scores)}
        self.non_tensor_batch = {
            'raw_prompt': [row['raw_prompt'] for row in rows],
            'reward_model': [row['reward_model'] for row in rows],
            'data_source': [row['data_source'] for row in rows],
            'extra_info': [row['extra_info'] for row in rows],
            'index': [row['index'] for row in rows],
            'uid': list(uids),
            'tools_kwargs': [row.get('tools_kwargs', {}) for row in rows],
            'interaction_kwargs': [
                row.get('interaction_kwargs', {}) for row in rows
            ],
            'question': [row['question'] for row in rows],
            'answer': [row['answer'] for row in rows],
            'num_turns': [2 for _ in rows],
            'acc': [[float(i), float(i) + 0.5] for i, _ in enumerate(rows)],
            '__num_turns__': [2 for _ in rows],
        }


class FakeBaseDataset:
    def __init__(self, length: int = 8):
        self.length = length
        self.current_task = 'task_a'

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        return {
            'question': f'question-{self.current_task}-{index}',
            'answer': f'answer-{index}',
            'raw_prompt': [
                {
                    'role': 'user',
                    'content': f'{self.current_task}:{index}',
                }
            ],
            'data_source': 'reasoning_gym',
            'reward_model': {'ground_truth': str(index)},
            'extra_info': {},
            'index': int(index),
        }

    def on_batch_end(self, _batch) -> None:
        return None


class PromptReplayTest(unittest.TestCase):
    def test_dataset_wraps_prompt_identity_across_task_switches(self) -> None:
        base_dataset = FakeBaseDataset()
        dataset = PromptReplayDataset(base_dataset)

        first_row = dataset[3]
        self.assertEqual(first_row['extra_info']['crg_task'], 'task_a')
        self.assertEqual(
            first_row['extra_info']['prompt_replay_key'],
            build_prompt_key('task_a', 3),
        )

        payload = PromptReplayPayload(
            prompt_key=build_prompt_key('task_a', 3),
            task_name='task_a',
            dataset_index=3,
            raw_prompt=first_row['raw_prompt'],
            data_source=first_row['data_source'],
            reward_model=first_row['reward_model'],
            extra_info=first_row['extra_info'],
        )
        base_dataset.current_task = 'task_b'
        dataset.install_replay_override(0, payload)

        replay_row = dataset[0]
        current_row = dataset[3]

        self.assertEqual(
            replay_row['extra_info']['prompt_replay_source'],
            'replay',
        )
        self.assertEqual(replay_row['extra_info']['crg_task'], 'task_a')
        self.assertEqual(
            replay_row['extra_info']['prompt_replay_key'],
            build_prompt_key('task_a', 3),
        )
        self.assertEqual(current_row['extra_info']['crg_task'], 'task_b')
        self.assertEqual(
            current_row['extra_info']['prompt_replay_key'],
            build_prompt_key('task_b', 3),
        )
        self.assertEqual(
            replay_row['question'],
            'question-task_a-3',
        )
        self.assertEqual(replay_row['answer'], 'answer-3')

    def test_sampler_respects_cooldown_then_replays_eligible_prompts(
        self,
    ) -> None:
        dataset = PromptReplayDataset(FakeBaseDataset())
        sampler = PromptReplaySampler(
            dataset,
            {
                'shuffle': False,
                'gen_batch_size': 4,
                'sampler': {
                    'enabled': True,
                    'replay_fraction': 0.5,
                    'cooldown_steps': 2,
                    'max_reuse': 3,
                    'min_pass_rate': 0.2,
                    'max_pass_rate': 0.7,
                },
            },
        )

        first_indices = sampler.next_batch_indices(batch_size=4)
        first_rows = [dataset[index] for index in first_indices]
        sampler.update(FakeBatch([0.5, 0.1, 0.8, 0.6], first_rows))

        second_indices = sampler.next_batch_indices(batch_size=4)
        self.assertEqual(len(dataset.replay_overrides), 0)
        second_rows = [dataset[index] for index in second_indices]
        sampler.update(FakeBatch([0.0, 0.0, 0.0, 0.0], second_rows))

        third_indices = sampler.next_batch_indices(batch_size=4)
        self.assertEqual(len(dataset.replay_overrides), 2)
        third_rows = [dataset[index] for index in third_indices]
        replay_keys = {
            row['extra_info']['prompt_replay_key']
            for row in third_rows
            if row['extra_info']['prompt_replay_source'] == 'replay'
        }
        self.assertEqual(
            replay_keys,
            {
                build_prompt_key('task_a', first_indices[0]),
                build_prompt_key('task_a', first_indices[3]),
            },
        )
        for row in third_rows:
            if row['extra_info']['prompt_replay_source'] == 'replay':
                self.assertIn('question', row)
                self.assertIn('answer', row)
                self.assertNotIn('num_turns', row)
                self.assertNotIn('acc', row)
                self.assertNotIn('__num_turns__', row)

    def test_checkpoint_eval_disables_replay_sampler_and_wraps_dataset(
        self,
    ) -> None:
        if OmegaConf is None:
            self.skipTest('omegaconf not installed in this local test env')

        config = OmegaConf.create(
            {
                'data': {
                    'shuffle': False,
                    'sampler': {
                        'enabled': True,
                        'class_name': 'PromptReplaySampler',
                    },
                },
            }
        )
        adjusted = disable_prompt_replay_sampler_for_eval(config)
        self.assertFalse(adjusted.data.sampler.enabled)

        wrapped = wrap_prompt_replay_eval_dataset(FakeBaseDataset())
        self.assertIsInstance(wrapped, PromptReplayDataset)

    def test_prepare_prompt_replay_manifest_uses_runtime_and_sampler_overrides(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            payload = prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_prompt_replay',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'prompt_replay',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': ['data.train_batch_size=8'],
                        'prompt_replay': {
                            'enabled': True,
                            'replay_fraction': 0.5,
                            'cooldown_steps': 5,
                            'max_reuse': 5,
                            'min_pass_rate': 0.24,
                            'max_pass_rate': 0.7,
                            'seed': 7,
                        },
                    },
                }
            )
            self.assertEqual(payload['method_id'], 'prompt_replay')
            self.assertEqual(payload['source'], 'main')
            self.assertTrue(payload['eval_enabled'])
            manifest_path = (
                output_root
                / 'prompt_replay'
                / 'unit_prompt_replay'
                / 'manifests'
                / 'launch.json'
            )
            self.assertTrue(manifest_path.is_file())
            launch_payload = __import__('json').loads(
                manifest_path.read_text(encoding='utf-8')
            )
            self.assertEqual(
                launch_payload['python_module'],
                'continual_reasoning_gym.core.adapters.prompt_replay.train',
            )
            self.assertIn(
                '++data.sampler.class_name=PromptReplaySampler',
                launch_payload['hydra_overrides'],
            )
            self.assertIn(
                '++data.sampler.class_path=pkg://continual_reasoning_gym.core.mechanisms.replay.prompt_replay',
                launch_payload['hydra_overrides'],
            )
            self.assertIn(
                '++data.sampler.seed=7',
                launch_payload['hydra_overrides'],
            )
            self.assertIn(
                'trainer.total_training_steps=500',
                launch_payload['hydra_overrides'],
            )
            self.assertIn(
                'trainer.save_freq=50',
                launch_payload['hydra_overrides'],
            )
            self.assertIn(
                'trainer.test_freq=50',
                launch_payload['hydra_overrides'],
            )
            self.assertIn(
                '+crl.steps_per_task=50',
                launch_payload['hydra_overrides'],
            )


if __name__ == '__main__':
    unittest.main()
