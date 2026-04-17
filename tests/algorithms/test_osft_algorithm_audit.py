from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKERS_FSDP_PATH = (
    REPO_ROOT / 'continual_reasoning_gym' / 'core' / 'adapters' / 'osft' / 'workers_fsdp.py'
)


class OSFTUtilsAuditTest(unittest.TestCase):
    def test_osft_utils_resume_and_dataloader_repair_contract(self):
        code = textwrap.dedent(
            """
            import json
            import pathlib
            import sys
            import types
            import importlib
            import os
            import tempfile
            import shutil
            import atexit

            repo_root = pathlib.Path.cwd()
            sys.path.insert(0, str(repo_root))

            temp_root = pathlib.Path(tempfile.mkdtemp(prefix="osft-audit-"))
            atexit.register(shutil.rmtree, temp_root, ignore_errors=True)

            fake_verl_root = temp_root / "fake-verl"
            fake_mini_trainer_src = temp_root / "fake-mini-trainer" / "src"
            fake_verl_root.mkdir(exist_ok=True)
            fake_mini_trainer_src.mkdir(parents=True, exist_ok=True)
            os.environ["VERL_UPSTREAM_ROOT"] = str(fake_verl_root)
            os.environ["MINI_TRAINER_SRC_ROOT"] = str(fake_mini_trainer_src)

            fake_torch = types.ModuleType("torch")
            fake_torch.float32 = "float32"
            fake_torch.float16 = "float16"
            fake_torch.bfloat16 = "bfloat16"
            sys.modules["torch"] = fake_torch

            fake_omegaconf = types.ModuleType("omegaconf")

            class DictConfig(dict):
                pass

            class ListConfig(list):
                pass

            class OmegaConf:
                @staticmethod
                def is_struct(_config):
                    return False

                @staticmethod
                def set_struct(_config, value=False):
                    return None

                @staticmethod
                def select(config, path, default=None):
                    current = config
                    for part in path.split("."):
                        if current is None:
                            return default
                        if hasattr(current, "get"):
                            current = current.get(part, default)
                        else:
                            current = getattr(current, part, default)
                    return current

            fake_omegaconf.DictConfig = DictConfig
            fake_omegaconf.ListConfig = ListConfig
            fake_omegaconf.OmegaConf = OmegaConf
            sys.modules["omegaconf"] = fake_omegaconf

            fake_task_config = types.ModuleType(
                "continual_reasoning_gym.core.task_config"
            )
            fake_task_config.load_and_merge_task_config = (
                lambda config, prefer_existing=False: config
            )
            fake_task_config.load_task_config = (
                lambda path: {"path": str(path)}
            )
            sys.modules["continual_reasoning_gym.core.task_config"] = (
                fake_task_config
            )

            module = importlib.import_module(
                "continual_reasoning_gym.core.adapters.osft.utils"
            )

            config = DictConfig(
                {
                    "actor_rollout_ref": {
                        "osft": {
                            "enabled": True,
                            "rank_ratio": 0.5,
                        }
                    },
                    "trainer": {
                        "resume_mode": "resume_path",
                        "resume_from_path": "/tmp/checkpoints/global_step_50",
                    },
                }
            )
            prepared = module.prepare_osft_training_config(config)
            repaired, changed = module.repair_crl_dataloader_state_dict(
                {
                    "_num_yielded": 0,
                    "_sampler_iter_yielded": 0,
                    "_sampler_iter_state": {"samples_yielded": 0},
                    "dataset_state": {"task_idx": 0, "train_steps": 0},
                },
                global_step=17,
                dataloader_len=6,
                train_batch_size=4,
                steps_per_task=5,
                task_count=3,
            )

            print(
                json.dumps(
                    {
                        "resume_mode": prepared["actor_rollout_ref"]["osft"][
                            "resume_mode"
                        ],
                        "resume_from_path": prepared["actor_rollout_ref"][
                            "osft"
                        ]["resume_from_path"],
                        "changed": changed,
                        "num_yielded": repaired["_num_yielded"],
                        "sampler_iter_yielded": repaired[
                            "_sampler_iter_yielded"
                        ],
                        "samples_yielded": repaired["_sampler_iter_state"][
                            "samples_yielded"
                        ],
                        "dataset_state": repaired["dataset_state"],
                    }
                )
            )
            """
        )

        result = subprocess.run(
            [sys.executable, '-c', code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload['resume_mode'], 'resume_path')
        self.assertEqual(
            payload['resume_from_path'],
            '/tmp/checkpoints/global_step_50',
        )
        self.assertTrue(payload['changed'])
        self.assertEqual(payload['num_yielded'], 5)
        self.assertEqual(payload['sampler_iter_yielded'], 5)
        self.assertEqual(payload['samples_yielded'], 20)
        self.assertEqual(
            payload['dataset_state'],
            {'task_idx': 0, 'train_steps': 16},
        )
        self.assertFalse((REPO_ROOT / 'fake-verl').exists())
        self.assertFalse((REPO_ROOT / 'fake-mini-trainer').exists())


class OSFTAutoModelPatchAuditTest(unittest.TestCase):
    def test_auto_model_patch_intercepts_and_forwards_osft_contract(self):
        code = textwrap.dedent(
            """
            import json
            import pathlib
            import sys
            import types
            import importlib
            import os
            import tempfile
            import shutil
            import atexit

            repo_root = pathlib.Path.cwd()
            sys.path.insert(0, str(repo_root))

            temp_root = pathlib.Path(tempfile.mkdtemp(prefix="osft-audit-"))
            atexit.register(shutil.rmtree, temp_root, ignore_errors=True)

            fake_verl_root = temp_root / "fake-verl"
            fake_mini_trainer_src = temp_root / "fake-mini-trainer" / "src"
            fake_verl_root.mkdir(exist_ok=True)
            fake_mini_trainer_src.mkdir(parents=True, exist_ok=True)
            os.environ["VERL_UPSTREAM_ROOT"] = str(fake_verl_root)
            os.environ["MINI_TRAINER_SRC_ROOT"] = str(fake_mini_trainer_src)

            fake_torch = types.ModuleType("torch")
            fake_torch.float32 = "float32"
            fake_torch.float16 = "float16"
            fake_torch.bfloat16 = "bfloat16"
            sys.modules["torch"] = fake_torch

            def make_loader(name):
                def _loader(cls, *args, **kwargs):
                    return {
                        "loader": name,
                        "args": list(args),
                        "kwargs": kwargs,
                    }
                return classmethod(_loader)

            fake_transformers = types.ModuleType("transformers")
            for name in (
                "AutoModel",
                "AutoModelForCausalLM",
                "AutoModelForImageTextToText",
                "AutoModelForVision2Seq",
            ):
                setattr(
                    fake_transformers,
                    name,
                    type(name, (), {"from_pretrained": make_loader(name)}),
                )
            sys.modules["transformers"] = fake_transformers

            from continual_reasoning_gym.core.adapters.osft.config import OSFTConfig

            module = importlib.import_module(
                "continual_reasoning_gym.core.adapters.osft.auto_model_patch"
            )

            class ActualModel:
                pass

            class FakeOSFTModel:
                @classmethod
                def from_pretrained(
                    cls,
                    pretrained_model_name_or_path,
                    *args,
                    **kwargs,
                ):
                    return types.SimpleNamespace(
                        pretrained_model_name_or_path=(
                            pretrained_model_name_or_path
                        ),
                        kwargs=kwargs,
                    )

            def fake_build_osft_kwargs(osft_rank_ratio, osft_target_patterns):
                return {
                    "built_rank_ratio": osft_rank_ratio,
                    "built_target_patterns": list(osft_target_patterns),
                }

            def fake_set_osft_dtypes(
                model,
                osft_upcast_dtype,
                osft_output_dtype,
            ):
                model.osft_upcast_dtype = osft_upcast_dtype
                model.osft_output_dtype = osft_output_dtype

            module.load_osft_patch_dependencies = lambda: (
                fake_build_osft_kwargs,
                fake_set_osft_dtypes,
                lambda actual_cls: FakeOSFTModel,
                lambda model_path: ActualModel,
            )

            config = OSFTConfig(
                enabled=True,
                rank_ratio=0.25,
                target_patterns=["self_attn.q_proj", "mlp.up_proj"],
                initialize_osft=False,
                fsdp2_lazy_init=True,
                log_patch_summary=False,
            )

            with module.patch_auto_model_classes_for_osft(
                "canonical/model/path",
                config,
            ) as patch_state:
                model = module.AutoModel.from_pretrained(
                    "runtime/model/path",
                    trust_remote_code=True,
                )

            print(
                json.dumps(
                    {
                        "hit_count": patch_state.hit_count,
                        "requested_loader_classes": (
                            patch_state.requested_loader_classes
                        ),
                        "resolved_model_paths": (
                            patch_state.resolved_model_paths
                        ),
                        "actual_model_class_name": (
                            patch_state.actual_model_class_name
                        ),
                        "osft_model_class_name": (
                            patch_state.osft_model_class_name
                        ),
                        "forwarded_rank_ratio": (
                            model.kwargs["built_rank_ratio"]
                        ),
                        "forwarded_target_patterns": (
                            model.kwargs["built_target_patterns"]
                        ),
                        "initialize_osft": model.kwargs["initialize_osft"],
                        "fsdp2_lazy_init": model.kwargs["fsdp2_lazy_init"],
                        "upcast_dtype": model.osft_upcast_dtype,
                        "output_dtype": model.osft_output_dtype,
                    }
                )
            )
            """
        )

        result = subprocess.run(
            [sys.executable, '-c', code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload['hit_count'], 1)
        self.assertEqual(payload['requested_loader_classes'], ['AutoModel'])
        self.assertEqual(
            payload['resolved_model_paths'],
            ['runtime/model/path'],
        )
        self.assertEqual(payload['actual_model_class_name'], 'ActualModel')
        self.assertEqual(payload['osft_model_class_name'], 'FakeOSFTModel')
        self.assertEqual(payload['forwarded_rank_ratio'], 0.25)
        self.assertEqual(
            payload['forwarded_target_patterns'],
            ['self_attn.q_proj', 'mlp.up_proj'],
        )
        self.assertFalse(payload['initialize_osft'])
        self.assertTrue(payload['fsdp2_lazy_init'])
        self.assertEqual(payload['upcast_dtype'], 'float32')
        self.assertEqual(payload['output_dtype'], 'bfloat16')
        self.assertFalse((REPO_ROOT / 'fake-verl').exists())
        self.assertFalse((REPO_ROOT / 'fake-mini-trainer').exists())


class OSFTWorkerContractAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = WORKERS_FSDP_PATH.read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)

    def find_function_source(self, name: str) -> str:
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                segment = ast.get_source_segment(self.source, node)
                if segment is None:
                    break
                return segment
        raise AssertionError(f'Function {name!r} not found')

    def test_worker_contract_delegates_svd_to_upstream(self):
        self.assertIn(
            'create_svd_dict = mini_trainer_osft_utils.create_svd_dict',
            self.source,
        )

    def test_resume_placeholder_build_uses_non_destructive_svd_stub(self):
        source = self.find_function_source('build_placeholder_osft_state_dict')
        self.assertIn('create_svd_dict(', source)
        self.assertIn('decompose_existing=False', source)
        self.assertIn('top_k=actor_module.osft_config[logical_key]', source)
        self.assertIn('use_meta=False', source)

    def test_rollout_sync_rejects_leftover_factor_keys(self):
        source = self.find_function_source(
            'prepare_osft_state_dict_for_rollout_sync'
        )
        self.assertIn('prepare_state_dict_for_save', source)
        self.assertIn("'.osft_'", source)
        self.assertIn('leftover_osft_keys', source)


if __name__ == '__main__':
    unittest.main()
