from __future__ import annotations

import unittest
from pathlib import Path

LIGHT_ADAPTER_TRAIN_FILES = (
    'continual_reasoning_gym/core/adapters/vanilla/train.py',
    'continual_reasoning_gym/core/adapters/ewc/train.py',
    'continual_reasoning_gym/core/adapters/fire/train.py',
    'continual_reasoning_gym/core/adapters/redo/train.py',
    'continual_reasoning_gym/core/adapters/prompt_replay/train.py',
    'continual_reasoning_gym/core/adapters/muon/train.py',
    'continual_reasoning_gym/core/adapters/splitlora/train.py',
)


class TrainModuleScaffoldTest(unittest.TestCase):
    def test_light_adapter_train_modules_use_shared_builder(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        for relative_path in LIGHT_ADAPTER_TRAIN_FILES:
            contents = (repo_root / relative_path).read_text(encoding='utf-8')
            self.assertIn(
                'build_reasoning_gym_ppo_main',
                contents,
                relative_path,
            )
            self.assertNotIn('@hydra.main', contents, relative_path)
            self.assertNotIn(
                'Path(__file__).resolve().parents[3]',
                contents,
                relative_path,
            )


if __name__ == '__main__':
    unittest.main()
