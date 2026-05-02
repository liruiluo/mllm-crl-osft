from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

try:
    from omegaconf import OmegaConf
except ModuleNotFoundError:  # pragma: no cover - dependency varies by host
    OmegaConf = None

from continual_reasoning_gym.evaluation import (
    build_eval_target_steps,
    build_single_task_eval_config,
    continual_learning_metrics,
    detect_visible_accelerator_count,
    evaluate_checkpoint_cl,
    parse_visible_device_count,
    resolve_closure_task_names,
    resolve_eval_task_names,
    select_target_steps,
)
from continual_reasoning_gym.evaluation import normalize_method_payload
from continual_reasoning_gym.integration import resolve_runtime_hooks
from continual_reasoning_gym.orchestration import (
    prepare_experiment_from_payload,
)
from continual_reasoning_gym.orchestration.run_execution import (
    run_prepared_experiment,
)
from continual_reasoning_gym.core.adapters.splitlora.state import TaskAdapterState
from continual_reasoning_gym.core.task_lifecycle import (
    current_task_name,
    install_task_switch_hook,
    resolve_initial_task_name,
)
from tools.eval.evaluate_checkpoint_cl import (
    build_parser as build_checkpoint_eval_parser,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_SCRIPT = REPO_ROOT / 'tools' / 'summarize_crg_runs.py'
TASK_SWITCH_STEP = 2


class PrepareAndRunExperimentTest(unittest.TestCase):
    def test_run_prepared_experiment_remaps_host_shadow_run_root(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            benchmark_root.mkdir(parents=True)
            run_root = (
                workspace_root
                / '运行产物'
                / '实验产物'
                / 'continual-reasoning-gym'
                / 'runs'
                / 'osft'
                / 'shadow_remap'
            )
            manifest_dir = run_root / 'manifests'
            manifest_dir.mkdir(parents=True)
            manifest = {
                'method_id': 'osft',
                'experiment_name': 'shadow_remap',
                'repo_root': str(benchmark_root),
                'run_root': str(run_root),
                'command': ['python', '-c', 'print("ok")'],
                'shell_command': 'python -c print("ok")',
                'python_module': 'continual_reasoning_gym.core.adapters.osft.train',
                'trainer_config_name': 'ppo_trainer',
                'source': 'main',
            }
            (manifest_dir / 'launch.json').write_text(
                json.dumps(manifest),
                encoding='utf-8',
            )
            host_shadow = Path(
                '/mnt/local0/luolirui/projects/crlvr/'
                '运行产物/实验产物/continual-reasoning-gym/runs/osft/shadow_remap'
            )
            args = Namespace(
                run_root=host_shadow,
                manifest=None,
                stage='train',
                dry_run=True,
                print_command_only=False,
            )
            with mock.patch(
                'continual_reasoning_gym.orchestration.run_execution.current_benchmark_root',
                return_value=benchmark_root,
            ):
                return_code = run_prepared_experiment(args)
            self.assertEqual(return_code, 0)
            status_payload = json.loads(
                (manifest_dir / 'run-status.json').read_text(
                    encoding='utf-8'
                )
            )
            self.assertEqual(status_payload['status'], 'dry_run')
            self.assertEqual(
                Path(status_payload['run_root']).resolve(),
                run_root.resolve(),
            )

    def test_prepare_manifest_honors_python_executable_env_override(
        self,
    ) -> None:
        old_value = os.environ.get('CRG_PYTHON_EXECUTABLE')
        os.environ['CRG_PYTHON_EXECUTABLE'] = 'python'
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                output_root = Path(tmp_dir) / 'runs'
                prepare_experiment_from_payload(
                    {
                        'experiment_name': 'unit_ewc_python_override',
                        'task_config': '/tmp/fake-task.yaml',
                        'model_path': 'Qwen/Qwen3-4B',
                        'output_root': str(output_root),
                        'method': {
                            'name': 'ewc',
                            'trainer_config_name': 'ppo_trainer',
                            'extra_overrides': [],
                            'ewc': {
                                'enabled': True,
                            },
                        },
                    }
                )
                launch_manifest = json.loads(
                    (
                        output_root
                        / 'ewc'
                        / 'unit_ewc_python_override'
                        / 'manifests'
                        / 'launch.json'
                    ).read_text(encoding='utf-8')
                )
                self.assertEqual(launch_manifest['command'][0], 'python')
        finally:
            if old_value is None:
                os.environ.pop('CRG_PYTHON_EXECUTABLE', None)
            else:
                os.environ['CRG_PYTHON_EXECUTABLE'] = old_value

    def test_prepare_splitlora_manifest_honors_python_executable_env_override(
        self,
    ) -> None:
        old_value = os.environ.get('CRG_PYTHON_EXECUTABLE')
        os.environ['CRG_PYTHON_EXECUTABLE'] = 'python'
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                output_root = Path(tmp_dir) / 'runs'
                prepare_experiment_from_payload(
                    {
                        'experiment_name': 'unit_splitlora_python_override',
                        'task_config': '/tmp/fake-task.yaml',
                        'model_path': 'Qwen/Qwen3-4B',
                        'output_root': str(output_root),
                        'method': {
                            'name': 'splitlora',
                            'trainer_config_name': 'ppo_trainer',
                            'extra_overrides': [],
                            'splitlora': {
                                'target_modules': ['q_proj', 'v_proj'],
                            },
                        },
                    }
                )
                launch_manifest = json.loads(
                    (
                        output_root
                        / 'splitlora'
                        / 'unit_splitlora_python_override'
                        / 'manifests'
                        / 'launch.json'
                    ).read_text(encoding='utf-8')
                )
                self.assertEqual(launch_manifest['command'][0], 'python')
        finally:
            if old_value is None:
                os.environ.pop('CRG_PYTHON_EXECUTABLE', None)
            else:
                os.environ['CRG_PYTHON_EXECUTABLE'] = old_value

    def test_checkpoint_eval_clamps_train_batch_to_nonempty(self) -> None:
        if OmegaConf is None:
            self.skipTest('omegaconf not installed in this test environment')

        base_config = OmegaConf.create(
            {
                'reasoning_gym': {
                    'dataset_size': 512,
                    'datasets': {
                        'task_a': {
                            'weight': 1.0,
                            'config': {},
                        }
                    },
                },
                'data': {
                    'train_batch_size': 512,
                    'gen_batch_size': 512,
                    'val_batch_size': None,
                },
                'trainer': {
                    'logger': ['console', 'wandb'],
                },
                'actor_rollout_ref': {
                    'model': {
                        'lora': {
                            'splitlora': {
                                'allow_task_reuse': False,
                            }
                        }
                    },
                    'actor': {
                        'ppo_mini_batch_size': 256,
                        'ppo_micro_batch_size_per_gpu': 10,
                    },
                    'rollout': {
                        'gpu_memory_utilization': 0.35,
                    }
                },
            }
        )

        config = build_single_task_eval_config(
            base_config,
            task_name='task_a',
            val_size_per_task=8,
            val_batch_size=None,
            rollout_gpu_memory_utilization=0.2,
        )

        self.assertEqual(config.reasoning_gym.dataset_size, 8)
        self.assertEqual(config.data.train_batch_size, 8)
        self.assertEqual(config.data.gen_batch_size, 8)
        self.assertEqual(config.data.val_batch_size, 8)
        self.assertEqual(config.actor_rollout_ref.actor.ppo_mini_batch_size, 8)
        self.assertEqual(
            config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
            1,
        )
        self.assertTrue(config.actor_rollout_ref.model.lora.splitlora.allow_task_reuse)
        self.assertEqual(config.trainer.logger, ['console'])
        self.assertEqual(
            config.actor_rollout_ref.rollout.gpu_memory_utilization,
            0.2,
        )
        self.assertTrue(config.actor_rollout_ref.rollout.enforce_eager)
        self.assertIsNone(config.actor_rollout_ref.rollout.cudagraph_capture_sizes)
        self.assertFalse(config.actor_rollout_ref.rollout.enable_sleep_mode)
        self.assertFalse(config.actor_rollout_ref.rollout.free_cache_engine)

    def test_parse_visible_device_count(self) -> None:
        self.assertIsNone(parse_visible_device_count(None))
        self.assertEqual(parse_visible_device_count(''), 0)
        self.assertEqual(parse_visible_device_count('-1'), 0)
        self.assertEqual(parse_visible_device_count('5'), 1)
        self.assertEqual(parse_visible_device_count('2,5,7'), 3)

    def test_detect_visible_accelerator_count_prefers_env(self) -> None:
        with mock.patch.dict(
            os.environ,
            {'CUDA_VISIBLE_DEVICES': '5,7'},
            clear=False,
        ):
            self.assertEqual(detect_visible_accelerator_count(), 2)

    def test_checkpoint_eval_caps_visible_gpu_count(self) -> None:
        if OmegaConf is None:
            self.skipTest('omegaconf not installed in this test environment')

        base_config = OmegaConf.create(
            {
                'reasoning_gym': {
                    'dataset_size': 512,
                    'datasets': {
                        'task_a': {
                            'weight': 1.0,
                            'config': {},
                        }
                    },
                },
                'data': {
                    'train_batch_size': 512,
                    'gen_batch_size': 512,
                    'val_batch_size': None,
                },
                'trainer': {
                    'logger': ['console', 'wandb'],
                    'n_gpus_per_node': 8,
                },
                'actor_rollout_ref': {
                    'actor': {
                        'ppo_mini_batch_size': 256,
                        'ppo_micro_batch_size_per_gpu': 10,
                    },
                    'rollout': {
                        'gpu_memory_utilization': 0.35,
                    },
                },
            }
        )

        with mock.patch.dict(
            os.environ,
            {'CUDA_VISIBLE_DEVICES': '5'},
            clear=False,
        ):
            config = build_single_task_eval_config(
                base_config,
                task_name='task_a',
                val_size_per_task=8,
                val_batch_size=None,
                rollout_gpu_memory_utilization=0.2,
            )

        self.assertEqual(config.trainer.n_gpus_per_node, 1)

    def test_checkpoint_eval_smoke_clamps_generation_cost(self) -> None:
        if OmegaConf is None:
            self.skipTest('omegaconf not installed in this test environment')

        base_config = OmegaConf.create(
            {
                'reasoning_gym': {
                    'dataset_size': 512,
                    'datasets': {
                        'task_a': {
                            'weight': 1.0,
                            'config': {},
                        }
                    },
                },
                'data': {
                    'train_batch_size': 512,
                    'gen_batch_size': 512,
                    'val_batch_size': None,
                    'max_response_length': 1024,
                },
                'trainer': {
                    'logger': ['console', 'wandb'],
                },
                'actor_rollout_ref': {
                    'actor': {
                        'ppo_mini_batch_size': 256,
                        'ppo_micro_batch_size_per_gpu': 10,
                    },
                    'rollout': {
                        'gpu_memory_utilization': 0.35,
                        'n': 5,
                    },
                },
            }
        )

        config = build_single_task_eval_config(
            base_config,
            task_name='task_a',
            val_size_per_task=8,
            val_batch_size=None,
            rollout_gpu_memory_utilization=0.2,
            smoke_mode=True,
        )

        self.assertEqual(config.data.max_response_length, 128)
        self.assertEqual(config.actor_rollout_ref.rollout.n, 1)

    def test_prepare_osft_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            payload = prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_osft',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'osft',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': ['data.train_batch_size=8'],
                        'osft': {
                            'rank_ratio': 0.5,
                            'target_patterns': [],
                            'initialize_osft': True,
                            'fsdp2_lazy_init': False,
                            'upcast_dtype': 'float32',
                            'output_dtype': 'bfloat16',
                        },
                    },
                }
            )
            self.assertEqual(payload['method_id'], 'osft')
            self.assertEqual(payload['source'], 'main')
            self.assertTrue(payload['eval_enabled'])
            self.assertEqual(str(payload['repo_root']), str(REPO_ROOT))
            self.assertEqual(
                payload['protocol_reference']['reference_kind'],
                'script-backed-baseline',
            )
            self.assertEqual(
                payload['protocol_reference']['defaults'][
                    'total_training_steps'
                ],
                500,
            )
            self.assertEqual(
                payload['protocol_reference']['defaults']['steps_per_task'],
                50,
            )
            self.assertNotIn(
                'gpu_count',
                payload['protocol_reference']['defaults'],
            )
            self.assertNotIn(
                'cpu_count',
                payload['protocol_reference']['defaults'],
            )
            self.assertTrue(
                (
                    output_root
                    / 'osft'
                    / 'unit_osft'
                    / 'manifests'
                    / 'command.sh'
                ).is_file()
            )
            self.assertTrue(
                (
                    output_root
                    / 'osft'
                    / 'unit_osft'
                    / 'manifests'
                    / 'eval.json'
                ).is_file()
            )
            launch_manifest = json.loads(
                (
                    output_root
                    / 'osft'
                    / 'unit_osft'
                    / 'manifests'
                    / 'launch.json'
                ).read_text(
                    encoding='utf-8',
                )
            )
            self.assertEqual(
                launch_manifest['command'][1],
                str(REPO_ROOT / 'tools' / 'run' / 'train_method_adapter.py'),
            )
            self.assertEqual(launch_manifest['command'][0], sys.executable)
            self.assertIn('--method-id', launch_manifest['command'])
            self.assertIn('osft', launch_manifest['command'])
            self.assertEqual(launch_manifest['source'], 'main')
            self.assertEqual(
                launch_manifest['protocol_reference'],
                payload['protocol_reference'],
            )
            hydra_searchpath = next(
                item.removeprefix('hydra.searchpath=[').removesuffix(']')
                for item in launch_manifest['hydra_overrides']
                if item.startswith('hydra.searchpath=[')
            )
            self.assertEqual(
                launch_manifest['runtime_context']['hydra_searchpath'],
                hydra_searchpath,
            )
            self.assertEqual(
                launch_manifest['runtime_context']['hydra_searchpath_source'],
                'workspace_root_verl',
            )
            self.assertIn(
                'trainer.total_training_steps=500',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'trainer.total_epochs=13',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'trainer.n_gpus_per_node=4',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'ray_kwargs.ray_init.num_cpus=96',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'trainer.save_freq=50',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'trainer.test_freq=50',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                '+crl.steps_per_task=50',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn(
                'actor_rollout_ref.actor.strategy=fsdp',
                launch_manifest['hydra_overrides'],
            )
            self.assertTrue(
                launch_manifest['protocol_reference']['reference_path'].endswith(
                    'mllm-crl/example_scripts/reasoning_gym/'
                    'crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh'
                )
            )
            self.assertEqual(
                launch_manifest['python_module'],
                'continual_reasoning_gym.core.adapters.osft.train',
            )
            self.assertIn(
                'actor_rollout_ref.actor.fsdp_config.use_orig_params=True',
                launch_manifest['hydra_overrides'],
            )
            self.assertIn('--method-root', launch_manifest['command'])
            self.assertEqual(
                launch_manifest['command'][
                    launch_manifest['command'].index('--method-root') + 1
                ],
                str(REPO_ROOT),
            )
            eval_manifest = json.loads(
                (
                    output_root
                    / 'osft'
                    / 'unit_osft'
                    / 'manifests'
                    / 'eval.json'
                ).read_text(
                    encoding='utf-8',
                )
            )
            self.assertEqual(eval_manifest['eval_kind'], 'osft_offline_hf')
            self.assertEqual(
                eval_manifest['protocol_reference'],
                launch_manifest['protocol_reference'],
            )
            self.assertEqual(
                eval_manifest['runtime_context'],
                launch_manifest['runtime_context'],
            )
            self.assertEqual(
                eval_manifest['exp_dir'],
                str(output_root / 'osft' / 'unit_osft' / 'checkpoints'),
            )
            self.assertTrue(
                str(eval_manifest['command'][1]).endswith(
                    'tools/eval/evaluate_osft_offline.py'
                )
            )

    def test_prepare_manifest_carries_external_base_ability_probe_set(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_muon_base_probe',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'base_ability': {
                        'enabled': True,
                        'source_family': 'external_generic',
                        'probe_set': 'rls_razor',
                        'suite_ids': [
                            'hellaswag',
                            'truthfulqa',
                            'mmlu',
                            'ifeval',
                            'winogrande',
                            'humaneval',
                        ],
                    },
                    'method': {
                        'name': 'muon',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                        'muon': {},
                    },
                }
            )
            run_root = output_root / 'muon' / 'unit_muon_base_probe'
            launch_manifest = json.loads(
                (run_root / 'manifests' / 'launch.json').read_text(
                    encoding='utf-8'
                )
            )
            eval_manifest = json.loads(
                (run_root / 'manifests' / 'eval.json').read_text(
                    encoding='utf-8'
                )
            )
            expected = {
                'enabled': True,
                'source_family': 'external_generic',
                'probe_set': 'rls_razor',
                'suite_ids': [
                    'hellaswag',
                    'truthfulqa',
                    'mmlu',
                    'ifeval',
                    'winogrande',
                    'humaneval',
                ],
            }
            self.assertEqual(launch_manifest['base_ability'], expected)
            self.assertEqual(eval_manifest['base_ability'], expected)
            self.assertEqual(
                eval_manifest['base_ability_input_path'],
                str(run_root / 'eval' / 'external_base_ability.json'),
            )
            self.assertEqual(
                eval_manifest['base_ability_template_path'],
                str(run_root / 'eval' / 'external_base_ability.template.json'),
            )
            template_path = (
                run_root / 'eval' / 'external_base_ability.template.json'
            )
            self.assertTrue(template_path.is_file())
            template = json.loads(template_path.read_text(encoding='utf-8'))
            self.assertEqual(template['probe_set'], 'rls_razor')
            self.assertEqual(
                template['suite_ids'],
                expected['suite_ids'],
            )
            self.assertNotIn(
                '--base-ability-input',
                eval_manifest['command'],
            )

    def test_checkpoint_eval_inherits_rollout_gpu_memory_utilization(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_muon_eval_util',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'muon',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [
                            'actor_rollout_ref.rollout.gpu_memory_utilization=0.78'
                        ],
                        'muon': {},
                    },
                }
            )
            run_root = output_root / 'muon' / 'unit_muon_eval_util'
            eval_manifest = json.loads(
                (run_root / 'manifests' / 'eval.json').read_text(
                    encoding='utf-8'
                )
            )
            self.assertIn(
                '--rollout-gpu-memory-utilization',
                eval_manifest['command'],
            )
            idx = eval_manifest['command'].index(
                '--rollout-gpu-memory-utilization'
            )
            self.assertEqual(eval_manifest['command'][idx + 1], '0.78')

    def test_run_prepared_experiment_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_splitlora',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'splitlora',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                        'splitlora': {
                            'target_modules': ['q_proj', 'v_proj'],
                        },
                    },
                }
            )
            run_root = output_root / 'splitlora' / 'unit_splitlora'
            args = Namespace(
                run_root=run_root,
                manifest=None,
                stage='train',
                dry_run=True,
                print_command_only=False,
            )
            return_code = run_prepared_experiment(args)
            self.assertEqual(return_code, 0)
            launch_manifest = json.loads(
                (run_root / 'manifests' / 'launch.json').read_text(
                    encoding='utf-8'
                )
            )
            self.assertEqual(
                launch_manifest['command'][1],
                str(
                    REPO_ROOT
                    / 'tools'
                    / 'run'
                    / 'train_method_adapter.py'
                ),
            )
            self.assertEqual(launch_manifest['command'][0], sys.executable)
            self.assertIn('--method-id', launch_manifest['command'])
            self.assertIn('splitlora', launch_manifest['command'])
            self.assertIn('--method-root', launch_manifest['command'])
            self.assertEqual(
                launch_manifest['command'][
                    launch_manifest['command'].index('--method-root') + 1
                ],
                str(REPO_ROOT),
            )
            eval_manifest = json.loads(
                (run_root / 'manifests' / 'eval.json').read_text(
                    encoding='utf-8'
                )
            )
            self.assertEqual(eval_manifest['eval_kind'], 'checkpoint_cl_local')
            self.assertEqual(eval_manifest['command'][0], sys.executable)
            self.assertEqual(
                eval_manifest['command'][1],
                str(
                    REPO_ROOT
                    / 'tools'
                    / 'eval'
                    / 'evaluate_checkpoint_cl.py'
                ),
            )
            self.assertEqual(eval_manifest['command'][3], 'splitlora')
            self.assertEqual(launch_manifest['source'], 'main')
            self.assertEqual(
                launch_manifest['python_module'],
                'continual_reasoning_gym.core.adapters.splitlora.train',
            )
            status_path = run_root / 'manifests' / 'run-status.json'
            self.assertTrue(status_path.is_file())
            status_payload = json.loads(
                status_path.read_text(encoding='utf-8')
            )
            self.assertEqual(status_payload['status'], 'dry_run')

    def test_run_prepared_eval_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_osft_eval',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'osft',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                        'osft': {},
                    },
                }
            )
            run_root = output_root / 'osft' / 'unit_osft_eval'
            args = Namespace(
                run_root=run_root,
                manifest=None,
                stage='eval',
                dry_run=True,
                print_command_only=False,
            )
            return_code = run_prepared_experiment(args)
            self.assertEqual(return_code, 0)
            eval_status_path = run_root / 'manifests' / 'eval-status.json'
            self.assertTrue(eval_status_path.is_file())
            eval_status_payload = json.loads(
                eval_status_path.read_text(encoding='utf-8')
            )
            self.assertEqual(eval_status_payload['status'], 'dry_run')

    def test_run_prepared_experiment_all_uses_sibling_eval_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_all_from_manifest',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'splitlora',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                        'splitlora': {
                            'target_modules': ['q_proj', 'v_proj'],
                        },
                    },
                }
            )
            run_root = output_root / 'splitlora' / 'unit_all_from_manifest'
            eval_manifest = json.loads(
                (run_root / 'manifests' / 'eval.json').read_text(
                    encoding='utf-8'
                )
            )
            return_code = run_prepared_experiment(
                Namespace(
                    run_root=None,
                    manifest=run_root / 'manifests' / 'launch.json',
                    stage='all',
                    dry_run=True,
                    print_command_only=False,
                )
            )
            self.assertEqual(return_code, 0)
            eval_status_payload = json.loads(
                (run_root / 'manifests' / 'eval-status.json').read_text(
                    encoding='utf-8'
                )
            )
            self.assertEqual(
                eval_status_payload['shell_command'],
                eval_manifest['shell_command'],
            )
            self.assertEqual(
                eval_status_payload['command'],
                eval_manifest['command'],
            )
            self.assertEqual(eval_status_payload['status'], 'dry_run')

    def test_run_prepared_eval_rejects_launch_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_eval_manifest_guard',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'osft',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                        'osft': {},
                    },
                }
            )
            run_root = output_root / 'osft' / 'unit_eval_manifest_guard'
            with self.assertRaisesRegex(ValueError, "expects eval.json"):
                run_prepared_experiment(
                    Namespace(
                        run_root=None,
                        manifest=run_root / 'manifests' / 'launch.json',
                        stage='eval',
                        dry_run=True,
                        print_command_only=False,
                    )
                )

    def test_run_prepared_experiment_all_rejects_mismatched_eval_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'unit_manifest_pair_guard',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'muon',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                    },
                }
            )
            run_root = output_root / 'muon' / 'unit_manifest_pair_guard'
            eval_path = run_root / 'manifests' / 'eval.json'
            eval_manifest = json.loads(eval_path.read_text(encoding='utf-8'))
            eval_manifest['experiment_name'] = 'other_experiment'
            eval_path.write_text(
                json.dumps(eval_manifest, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(
                ValueError,
                'train/eval manifest mismatch for experiment_name',
            ):
                run_prepared_experiment(
                    Namespace(
                        run_root=None,
                        manifest=run_root / 'manifests' / 'launch.json',
                        stage='all',
                        dry_run=True,
                        print_command_only=False,
                    )
                )

    def test_summarize_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_root = Path(tmp_dir) / 'runs'
            prepare_experiment_from_payload(
                {
                    'experiment_name': 'summary_osft',
                    'task_config': '/tmp/fake-task.yaml',
                    'model_path': 'Qwen/Qwen3-4B',
                    'output_root': str(output_root),
                    'method': {
                        'name': 'osft',
                        'trainer_config_name': 'ppo_trainer',
                        'extra_overrides': [],
                        'osft': {},
                    },
                }
            )
            run_prepared_experiment(
                Namespace(
                    run_root=output_root / 'osft' / 'summary_osft',
                    manifest=None,
                    stage='train',
                    dry_run=True,
                    print_command_only=False,
                )
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(SUMMARY_SCRIPT),
                    '--runs-root',
                    str(output_root),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(result.stdout)
            self.assertEqual(len(payload), 1)
            self.assertEqual(payload[0]['method_id'], 'osft')
            self.assertEqual(payload[0]['status'], 'dry_run')
            self.assertEqual(payload[0]['eval_status'], 'prepared')


class TaskLifecycleTest(unittest.TestCase):
    def test_resolve_initial_task_name(self) -> None:
        class DummyDataset:
            current_task = 'algebra'

        dataset = DummyDataset()
        self.assertEqual(current_task_name(dataset), 'algebra')
        self.assertEqual(
            resolve_initial_task_name(dataset, 'fallback'),
            'algebra',
        )

    def test_install_task_switch_hook(self) -> None:
        events: list[tuple[str, str]] = []

        class DummyDataset:
            def __init__(self) -> None:
                self.current_task = 'task_0'
                self._step = 0

            def on_batch_end(self, unused_batch) -> None:
                del unused_batch
                self._step += 1
                if self._step == TASK_SWITCH_STEP:
                    self.current_task = 'task_1'

        dataset = DummyDataset()
        installed = install_task_switch_hook(
            dataset,
            on_task_switch=lambda prev, curr: events.append((prev, curr)),
        )
        self.assertTrue(installed)
        dataset.on_batch_end(None)
        dataset.on_batch_end(None)
        self.assertEqual(events, [('task_0', 'task_1')])


class SplitLoRARuntimeStateTest(unittest.TestCase):
    def test_task_adapter_state_roundtrip(self) -> None:
        state = TaskAdapterState()
        first = state.ensure_task('task_a', adapter_name='default')
        second = state.ensure_task('task_b', adapter_name='task_1')
        state.activate('task_b')
        state.mark_initialized('task_a')
        state.mark_finalized('task_a')
        state.freeze_inactive()

        self.assertEqual(first.task_index, 0)
        self.assertEqual(second.task_index, 1)
        self.assertFalse(state.slots['task_a'].trainable)
        self.assertTrue(state.slots['task_b'].trainable)
        self.assertEqual(state.next_adapter_name(), 'task_0')

        restored = TaskAdapterState.from_dict(state.to_dict())
        self.assertEqual(restored.active_task, 'task_b')
        self.assertTrue(restored.slots['task_a'].finalized)
        self.assertEqual(restored.slots['task_b'].adapter_name, 'task_1')


class NormalizationTest(unittest.TestCase):
    def test_normalize_checkpoint_cl_payload(self) -> None:
        payload = {
            'tasks': ['task_a', 'task_b'],
            'perf': [[0.6, 0.1], [0.5, 0.7]],
            'cl_metrics': {
                'avg_success_rate': 0.6,
                'backward_transfer': -0.1,
                'zero_shot_forward_transfer': 0.05,
            },
        }
        normalized = normalize_method_payload('splitlora', payload)
        self.assertEqual(normalized['method_id'], 'splitlora')
        self.assertEqual(normalized['source_format'], 'checkpoint-cl-eval')
        self.assertAlmostEqual(normalized['summary']['ACC'], 0.6)

    def test_normalize_osft_offline_payload(self) -> None:
        payload = {
            'task_names': ['task_a', 'task_b'],
            'perf_matrix': [[0.8, None], [0.7, 0.6]],
            'metrics': {
                'avg_success_rate': 0.65,
                'backward_transfer': -0.1,
                'zero_shot_forward_transfer': None,
            },
        }
        normalized = normalize_method_payload('osft', payload)
        self.assertEqual(normalized['method_id'], 'osft')
        self.assertEqual(
            normalized['source_format'],
            'mllm-crl-osft-offline-hf',
        )
        self.assertAlmostEqual(normalized['summary']['BWT'], -0.1)


class CheckpointEvalHelpersTest(unittest.TestCase):
    def test_splitlora_runtime_hooks_point_to_main_repo(self) -> None:
        loader_module, runner_module = resolve_runtime_hooks('splitlora')
        self.assertEqual(loader_module, 'continual_reasoning_gym.core.task_config')
        self.assertEqual(
            runner_module,
            'continual_reasoning_gym.core.adapters.splitlora.task_runner',
        )

    def test_select_target_steps(self) -> None:
        available = [47, 52, 98, 151]
        self.assertEqual(
            select_target_steps(
                available,
                [50, 100, 150],
                selection='nearest',
            ),
            [52, 98, 151],
        )
        self.assertEqual(
            select_target_steps(available, [50, 100, 150], selection='next'),
            [52, 151, 151],
        )
        self.assertEqual(
            select_target_steps(available, [50, 100, 150], selection='prev'),
            [47, 98, 98],
        )

    def test_build_eval_target_steps_for_subset(self) -> None:
        self.assertEqual(
            build_eval_target_steps(
                ['task_b', 'task_d'],
                full_task_order=['task_a', 'task_b', 'task_c', 'task_d'],
                steps_per_task=50,
            ),
            [100, 200],
        )

    def test_resolve_eval_task_names_auto_subsets_partial_run(self) -> None:
        self.assertEqual(
            resolve_eval_task_names(
                ['task_a', 'task_b', 'task_c'],
                tasks=None,
                available_steps=[5, 6],
            ),
            ['task_a', 'task_b'],
        )

    def test_resolve_closure_task_names_uses_exact_diagonal_steps(
        self,
    ) -> None:
        self.assertEqual(
            resolve_closure_task_names(
                ['task_a', 'task_b', 'task_c', 'task_d'],
                tasks=None,
                available_steps=[100, 200],
                steps_per_task=50,
            ),
            ['task_b', 'task_d'],
        )

    def test_checkpoint_eval_cli_defaults_to_closure_without_baseline(
        self,
    ) -> None:
        args = build_checkpoint_eval_parser().parse_args(
            [
                '--method',
                'vanilla',
                '--repo-root',
                '/tmp/repo',
                '--exp-dir',
                '/tmp/exp',
                '--out',
                '/tmp/out.json',
            ]
        )
        self.assertEqual(args.eval_mode, 'closure')
        self.assertIsNone(args.baseline)

    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.'
        'evaluate_single_task_checkpoint'
    )
    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.'
        'extract_train_log_diagonal_scores'
    )
    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.list_global_steps'
    )
    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.load_exp_config'
    )
    def test_evaluate_checkpoint_cl_closure_materializes_diagonal_and_final_row(
        self,
        mock_load_exp_config,
        mock_list_global_steps,
        mock_extract_train_log_diagonal_scores,
        mock_evaluate_single_task_checkpoint,
    ) -> None:
        if OmegaConf is None:
            self.skipTest('omegaconf not installed in this test environment')

        mock_load_exp_config.return_value = OmegaConf.create(
            {
                'reasoning_gym': {
                    'datasets': {
                        'task_a': {},
                        'task_b': {},
                        'task_c': {},
                    }
                },
                'crl': {
                    'steps_per_task': 50,
                },
            }
        )
        mock_list_global_steps.return_value = [50, 100, 150]
        mock_extract_train_log_diagonal_scores.return_value = {}

        def fake_evaluate_single_task_checkpoint(**kwargs):
            task_name = kwargs['task_name']
            checkpoint_steps = kwargs['checkpoint_steps']
            expected = {
                'task_a': {
                    'steps': [50, 150],
                    'scores': [0.11, 0.71],
                },
                'task_b': {
                    'steps': [100, 150],
                    'scores': [0.22, 0.82],
                },
                'task_c': {
                    'steps': [150],
                    'scores': [0.93],
                },
            }
            self.assertEqual(
                checkpoint_steps,
                expected[task_name]['steps'],
            )
            return expected[task_name]['scores'], None

        mock_evaluate_single_task_checkpoint.side_effect = (
            fake_evaluate_single_task_checkpoint
        )

        payload = evaluate_checkpoint_cl(
            method_id='vanilla',
            repo_root=REPO_ROOT,
            benchmark_root=REPO_ROOT,
            exp_dir=REPO_ROOT,
            eval_mode='closure',
            selection='exact',
            val_size_per_task=8,
            val_batch_size=None,
            baseline_enabled=False,
            metric='mean@1',
            steps=None,
            tasks=None,
            single_task_exp=None,
            rollout_gpu_memory_utilization=None,
        )

        self.assertEqual(payload['tasks'], ['task_a', 'task_b', 'task_c'])
        self.assertEqual(payload['selected_checkpoint_steps'], [50, 100, 150])
        self.assertEqual(payload['final_checkpoint_step'], 150)
        self.assertIsNone(payload['baseline'])
        self.assertEqual(
            payload['perf'],
            [
                [0.11, None, None],
                [None, 0.22, None],
                [0.71, 0.82, 0.93],
            ],
        )
        self.assertEqual(
            payload['selected_diagonal_sources'],
            ['checkpoint', 'checkpoint', 'checkpoint'],
        )
        self.assertEqual(
            payload['cl_metrics'],
            {
                'avg_success_rate': 0.82,
                'zero_shot_forward_transfer': None,
                'learning_forward_transfer': None,
                'backward_transfer': 0.6,
            },
        )

    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.'
        'evaluate_single_task_checkpoint'
    )
    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.'
        'extract_train_log_diagonal_scores'
    )
    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.list_global_steps'
    )
    @mock.patch(
        'continual_reasoning_gym.evaluation.checkpoint_eval.load_exp_config'
    )
    def test_evaluate_checkpoint_cl_closure_prefers_train_log_diagonal(
        self,
        mock_load_exp_config,
        mock_list_global_steps,
        mock_extract_train_log_diagonal_scores,
        mock_evaluate_single_task_checkpoint,
    ) -> None:
        if OmegaConf is None:
            self.skipTest('omegaconf not installed in this test environment')

        mock_load_exp_config.return_value = OmegaConf.create(
            {
                'reasoning_gym': {
                    'datasets': {
                        'task_a': {},
                        'task_b': {},
                        'task_c': {},
                    }
                },
                'crl': {
                    'steps_per_task': 50,
                },
            }
        )
        mock_list_global_steps.return_value = [150]
        mock_extract_train_log_diagonal_scores.return_value = {
            50: 0.11,
            100: 0.22,
            150: 0.33,
        }

        def fake_evaluate_single_task_checkpoint(**kwargs):
            self.assertEqual(kwargs['checkpoint_steps'], [150])
            expected = {
                'task_a': [0.71],
                'task_b': [0.82],
                'task_c': [0.93],
            }
            return expected[kwargs['task_name']], None

        mock_evaluate_single_task_checkpoint.side_effect = (
            fake_evaluate_single_task_checkpoint
        )

        payload = evaluate_checkpoint_cl(
            method_id='vanilla',
            repo_root=REPO_ROOT,
            benchmark_root=REPO_ROOT,
            exp_dir=REPO_ROOT,
            eval_mode='closure',
            selection='exact',
            val_size_per_task=8,
            val_batch_size=None,
            baseline_enabled=False,
            metric='mean@1',
            steps=None,
            tasks=None,
            single_task_exp=None,
            rollout_gpu_memory_utilization=None,
        )

        self.assertEqual(payload['tasks'], ['task_a', 'task_b', 'task_c'])
        self.assertEqual(payload['selected_checkpoint_steps'], [50, 100, 150])
        self.assertEqual(
            payload['selected_diagonal_sources'],
            ['train_log', 'train_log', 'train_log'],
        )
        self.assertEqual(payload['final_checkpoint_step'], 150)
        self.assertEqual(
            payload['perf'],
            [
                [0.11, None, None],
                [None, 0.22, None],
                [0.71, 0.82, 0.93],
            ],
        )

    def test_continual_learning_metrics_matches_reference_fixture(
        self,
    ) -> None:
        payload = json.loads(
            (
                REPO_ROOT
                / 'tests'
                / 'fixtures'
                / 'eval_payloads'
                / 'continual_learning_metrics_fixture.json'
            ).read_text(encoding='utf-8')
        )
        metrics = continual_learning_metrics(
            payload['perf'],
            baseline=payload['baseline'],
            single_task_final=payload['single_task_final'],
        )
        self.assertAlmostEqual(
            metrics['avg_success_rate'],
            payload['cl_metrics']['avg_success_rate'],
        )
        self.assertAlmostEqual(
            metrics['backward_transfer'],
            payload['cl_metrics']['backward_transfer'],
        )
        self.assertAlmostEqual(
            metrics['zero_shot_forward_transfer'],
            payload['cl_metrics']['zero_shot_forward_transfer'],
        )


if __name__ == '__main__':
    unittest.main()
