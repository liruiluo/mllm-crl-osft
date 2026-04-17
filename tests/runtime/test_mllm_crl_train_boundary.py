from __future__ import annotations

import unittest
from pathlib import Path

RUNTIME_TRAIN_FILES = (
    'continual_reasoning_gym/core/adapters/vanilla/train.py',
    'continual_reasoning_gym/core/adapters/ewc/train.py',
    'continual_reasoning_gym/core/adapters/fire/train.py',
    'continual_reasoning_gym/core/adapters/redo/train.py',
    'continual_reasoning_gym/core/adapters/prompt_replay/train.py',
    'continual_reasoning_gym/core/adapters/muon/train.py',
)

TASK_RUNNER_FILES = (
    'continual_reasoning_gym/core/adapters/ewc/task_runner.py',
    'continual_reasoning_gym/core/adapters/fire/task_runner.py',
    'continual_reasoning_gym/core/adapters/redo/task_runner.py',
    'continual_reasoning_gym/core/adapters/prompt_replay/task_runner.py',
    'continual_reasoning_gym/core/adapters/splitlora/task_runner.py',
    'continual_reasoning_gym/core/adapters/osft/task_runner.py',
    'continual_reasoning_gym/evaluation/checkpoint_eval.py',
)


class MLLMCRLTrainBoundaryTest(unittest.TestCase):
    def test_runtime_train_modules_do_not_import_mllm_crl_train(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        for relative_path in RUNTIME_TRAIN_FILES:
            contents = (repo_root / relative_path).read_text(encoding='utf-8')
            self.assertNotIn('mllm_crl.train', contents, relative_path)

    def test_substrate_imports_are_centralized_via_bridge(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        allowed = {
            'continual_reasoning_gym/integration/substrate_bridge.py',
        }
        hits: list[str] = []
        for path in (repo_root / 'continual_reasoning_gym').rglob('*.py'):
            rel = path.relative_to(repo_root).as_posix()
            contents = path.read_text(encoding='utf-8')
            if (
                'mllm_crl.' in contents
                or 'from mllm_crl' in contents
                or 'import mllm_crl' in contents
            ):
                hits.append(rel)
        self.assertEqual(sorted(hits), sorted(allowed))

    def test_benchmark_task_runners_do_not_import_substrate_dataset_hooks(
        self,
    ) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        forbidden = (
            'mllm_crl.task.reasoning_gym.datasets',
            'mllm_crl.task.reasoning_gym.crl_datasets',
            'mllm_crl.task.reasoning_gym.task_runner',
        )
        for relative_path in TASK_RUNNER_FILES:
            contents = (repo_root / relative_path).read_text(encoding='utf-8')
            for marker in forbidden:
                self.assertNotIn(
                    marker,
                    contents,
                    f'{relative_path}: {marker}',
                )

    def test_no_active_vendored_task_config_path_references(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        forbidden = 'mllm_crl/task/reasoning_gym/config'
        allowed_prefixes = (
            'docs/',
            'memory/',
            'tests/fixtures/',
        )
        hits: list[str] = []
        for path in repo_root.rglob('*'):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if rel in {
                'tests/runtime/test_mllm_crl_train_boundary.py',
            }:
                continue
            if rel.startswith(allowed_prefixes):
                continue
            if path.suffix in {
                '.json',
                '.log',
                '.png',
                '.jpg',
                '.jpeg',
                '.pdf',
            }:
                continue
            try:
                contents = path.read_text(encoding='utf-8')
            except UnicodeDecodeError:
                continue
            if forbidden in contents:
                hits.append(rel)
        self.assertEqual(hits, [])
