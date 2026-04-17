from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from continual_reasoning_gym.core.adapters.osft.offline_cl_eval import (
    build_osft_eval_task_config,
    load_cached_final_row,
    resolve_osft_checkpoint_root,
    resolve_osft_config_path,
    resolve_osft_eval_task_names,
)


class TestLoadCachedFinalRow(unittest.TestCase):
    def test_returns_cache_hit_when_all_tasks_exist(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'final_row.json'
            payload = {
                'task_results': [
                    {'task_name': 'a', 'mean_score': 0.1},
                    {'task_name': 'b', 'mean_score': 0.2},
                ]
            }
            path.write_text(json.dumps(payload), encoding='utf-8')

            cached, partial, start_idx = load_cached_final_row(path, 2)

            self.assertEqual(start_idx, 2)
            self.assertEqual(partial, payload['task_results'])
            self.assertEqual(cached, payload)

    def test_returns_partial_progress_when_not_all_tasks_exist(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'final_row.json'
            payload = {
                'task_results': [
                    {'task_name': 'a', 'mean_score': 0.1},
                ]
            }
            path.write_text(json.dumps(payload), encoding='utf-8')

            cached, partial, start_idx = load_cached_final_row(path, 2)

            self.assertIsNone(cached)
            self.assertEqual(start_idx, 1)
            self.assertEqual(partial, payload['task_results'])

    def test_raises_when_cached_task_count_exceeds_expected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'final_row.json'
            payload = {
                'task_results': [
                    {'task_name': 'a', 'mean_score': 0.1},
                    {'task_name': 'b', 'mean_score': 0.2},
                    {'task_name': 'c', 'mean_score': 0.3},
                ]
            }
            path.write_text(json.dumps(payload), encoding='utf-8')

            with self.assertRaisesRegex(
                ValueError,
                'existing final_row_output has 3 tasks',
            ):
                load_cached_final_row(path, 2)


class TestOSFTEvalHelpers(unittest.TestCase):
    def test_resolve_osft_checkpoint_root_falls_back_to_run_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_root = Path(tmpdir) / 'runs' / 'osft' / 'unit'
            exp_dir = run_root / 'eval' / 'upstream_exp'
            checkpoints = run_root / 'checkpoints' / 'global_step_2' / 'actor'
            exp_dir.mkdir(parents=True)
            checkpoints.mkdir(parents=True)
            final_row_output = run_root / 'eval' / 'osft_final_row.json'
            final_row_output.parent.mkdir(parents=True, exist_ok=True)

            checkpoint_root, checkpoint_steps = resolve_osft_checkpoint_root(
                exp_dir,
                final_row_output_path=final_row_output,
            )

            self.assertEqual(
                checkpoint_root,
                (run_root / 'checkpoints').resolve(),
            )
            self.assertEqual(checkpoint_steps, [2])

    def test_resolve_osft_eval_task_names_auto_subsets_partial_run(self):
        task_names = ['task_a', 'task_b', 'task_c']
        subset = resolve_osft_eval_task_names(task_names, [1, 2])
        self.assertEqual(subset, ['task_a', 'task_b'])

    def test_build_osft_eval_task_config_writes_subset(self):
        if importlib.util.find_spec('omegaconf') is None:
            self.skipTest('omegaconf not installed in this test environment')
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            task_config = root / 'task_config.yaml'
            task_config.write_text(
                '\n'.join(
                    [
                        'reasoning_gym:',
                        '  developer_prompt: reasoning_gym',
                        '  datasets:',
                        '    task_a:',
                        '      config: {}',
                        '    task_b:',
                        '      config: {}',
                        '    task_c:',
                        '      config: {}',
                    ]
                ),
                encoding='utf-8',
            )

            subset_path = build_osft_eval_task_config(
                task_config,
                ['task_a', 'task_b'],
                output_dir=root,
            )

            self.assertTrue(subset_path.is_file())
            text = subset_path.read_text(encoding='utf-8')
            self.assertIn('task_a', text)
            self.assertIn('task_b', text)
            self.assertNotIn('task_c', text)

    def test_resolve_osft_config_path_falls_back_to_run_hydra(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_root = Path(tmpdir) / 'runs' / 'osft' / 'unit'
            exp_dir = run_root / 'checkpoints'
            output_path = run_root / 'eval' / 'osft_raw_cl_eval.json'
            hydra_config = run_root / 'hydra' / '.hydra' / 'config.yaml'
            exp_dir.mkdir(parents=True)
            output_path.parent.mkdir(parents=True)
            hydra_config.parent.mkdir(parents=True)
            hydra_config.write_text('dummy: true\n', encoding='utf-8')

            resolved = resolve_osft_config_path(
                exp_dir,
                output_path=output_path,
            )

            self.assertEqual(resolved, hydra_config)


if __name__ == '__main__':
    unittest.main()
