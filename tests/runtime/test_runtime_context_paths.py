from __future__ import annotations

import importlib.util
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from continual_reasoning_gym.core.protocol import build_canonical_protocol_reference
from continual_reasoning_gym.integration import install_runtime_context
from continual_reasoning_gym.integration.runtime_paths import (
    build_hydra_runtime_context,
    build_model_runtime_context,
    remap_path_into_repo,
    resolve_default_hydra_searchpath,
    resolve_default_hydra_searchpath_context,
    resolve_default_model_path_context,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_MODULE_PATH = (
    REPO_ROOT / 'continual_reasoning_gym' / 'core' / 'adapters' / 'osft' / 'upstream.py'
)


def load_osft_upstream_module():
    module_name = 'tests.osft_methods_upstream_for_test'
    spec = importlib.util.spec_from_file_location(
        module_name,
        UPSTREAM_MODULE_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f'failed to load module spec for {UPSTREAM_MODULE_PATH}'
        )

    def fake_to_container(value, *, resolve=False):
        del resolve
        return value

    module = importlib.util.module_from_spec(spec)
    fake_omegaconf = types.SimpleNamespace(
        DictConfig=dict,
        OmegaConf=types.SimpleNamespace(
            create=lambda value: value,
            to_container=fake_to_container,
        ),
    )
    with mock.patch.dict(os.sys.modules, {'omegaconf': fake_omegaconf}):
        spec.loader.exec_module(module)
    return module


class RuntimeContextPathResolutionTest(unittest.TestCase):
    def test_resolve_default_hydra_searchpath_prefers_existing_candidate(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            missing = root / 'missing'
            hydra_dir = root / 'verl' / 'verl' / 'trainer' / 'config'
            hydra_dir.mkdir(parents=True)
            result = resolve_default_hydra_searchpath([missing, hydra_dir])
            self.assertEqual(result, f'file://{hydra_dir.resolve()}')

    def test_resolve_default_hydra_searchpath_context_records_source(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            hydra_dir = root / 'verl' / 'verl' / 'trainer' / 'config'
            hydra_dir.mkdir(parents=True)
            context = resolve_default_hydra_searchpath_context(
                [('workspace_root_verl', hydra_dir)]
            )
            self.assertEqual(context.searchpath, f'file://{hydra_dir.resolve()}')
            self.assertEqual(context.source, 'workspace_root_verl')

    def test_build_hydra_runtime_context_marks_workspace_root_source(
        self,
    ) -> None:
        context = build_hydra_runtime_context(
            'file:///home/leadtek/Downloads/projects/'
            'crl-benchmark-workspace/verl/verl/trainer/config'
        )
        self.assertEqual(
            context['hydra_searchpath_source'],
            'workspace_root_verl',
        )
        self.assertEqual(
            context['hydra_searchpath_kind'],
            'runtime-substrate',
        )

    def test_resolve_default_model_path_context_prefers_workspace_sibling(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            model_dir = root / 'models' / 'Qwen3-4B'
            model_dir.mkdir(parents=True)
            context = resolve_default_model_path_context(
                [('workspace_root_models', model_dir)]
            )
            self.assertEqual(context.model_path, str(model_dir.resolve()))
            self.assertEqual(context.source, 'workspace_root_models')

    def test_resolve_default_model_path_context_falls_back_to_canonical(
        self,
    ) -> None:
        context = resolve_default_model_path_context(
            [('workspace_root_models', Path('/definitely/missing/qwen'))]
        )
        self.assertEqual(
            context.model_path,
            '/models/zhangguoxi/Qwen3-4B',
        )
        self.assertEqual(context.source, 'canonical_default')

    def test_build_model_runtime_context_marks_workspace_root_source(
        self,
    ) -> None:
        context = build_model_runtime_context(
            '/home/leadtek/Downloads/projects/'
            'crl-benchmark-workspace/code/models/Qwen3-4B'
        )
        self.assertEqual(
            context['model_path_source'],
            'workspace_root_models',
        )
        self.assertEqual(
            context['model_path_kind'],
            'runtime-substrate',
        )

    def test_remap_path_into_repo_maps_host_shadow_path(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            manifest_path = (
                workspace_root
                / '运行产物'
                / '实验产物'
                / 'continual-reasoning-gym'
                / 'demo'
                / 'manifests'
                / 'launch.json'
            )
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text('{}', encoding='utf-8')
            host_shadow = Path(
                '/mnt/local0/luolirui/projects/crlvr/'
                '运行产物/实验产物/continual-reasoning-gym/demo/manifests/launch.json'
            )
            self.assertEqual(
                remap_path_into_repo(
                    host_shadow,
                    repo_root=benchmark_root,
                ),
                manifest_path.resolve(),
            )

    def test_remap_path_into_repo_prefers_repo_copy_over_existing_shadow(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            workspace_root = tmp_root / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            manifest_path = (
                workspace_root
                / '运行产物'
                / '实验产物'
                / 'continual-reasoning-gym'
                / 'demo'
                / 'manifests'
                / 'launch.json'
            )
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text('{}', encoding='utf-8')
            shadow_path = (
                tmp_root
                / 'mnt'
                / 'local0'
                / 'luolirui'
                / 'projects'
                / 'crlvr'
                / '运行产物'
                / '实验产物'
                / 'continual-reasoning-gym'
                / 'demo'
                / 'manifests'
                / 'launch.json'
            )
            shadow_path.parent.mkdir(parents=True)
            shadow_path.write_text('{"shadow": true}', encoding='utf-8')
            self.assertEqual(
                remap_path_into_repo(
                    shadow_path,
                    repo_root=benchmark_root,
                ),
                manifest_path.resolve(),
            )

    def test_osft_canonical_protocol_prefers_workspace_sibling_script(
        self,
    ) -> None:
        protocol_reference = build_canonical_protocol_reference('osft')
        reference_path = Path(protocol_reference['reference_path'])
        self.assertTrue(reference_path.is_file())
        self.assertEqual(
            reference_path.name,
            'crl_tasks_algorithmic_qwen3_4b_grpo_fsdp_vllm_910b.sh',
        )
        self.assertIn(
            'mllm-crl/example_scripts/reasoning_gym',
            str(reference_path),
        )

    def test_install_runtime_context_accepts_workspace_verl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            verl_root = workspace_root / 'verl'
            benchmark_root.mkdir(parents=True)
            verl_root.mkdir(parents=True)

            with mock.patch.dict(
                os.environ,
                {
                    key: value
                    for key, value in os.environ.items()
                    if key
                    not in {
                        'MLLM_CRL_UPSTREAM_ROOT',
                        'VERL_UPSTREAM_ROOT',
                        'MINI_TRAINER_SRC_ROOT',
                    }
                },
                clear=True,
            ):
                env_map = install_runtime_context(
                    method_id='splitlora',
                    repo_root=benchmark_root,
                    benchmark_root=benchmark_root,
                )

            self.assertEqual(env_map['VERL_UPSTREAM_ROOT'], str(verl_root))

    def test_install_runtime_context_prefers_workspace_sibling_mllm_crl(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            repo_root = benchmark_root / 'results' / 'prepared'
            verl_root = workspace_root / 'verl'
            mllm_crl_root = workspace_root / 'mllm-crl'
            benchmark_root.mkdir(parents=True)
            repo_root.mkdir(parents=True)
            verl_root.mkdir(parents=True)
            mllm_crl_root.mkdir(parents=True)

            with mock.patch.dict(
                os.environ,
                {
                    key: value
                    for key, value in os.environ.items()
                    if key
                    not in {
                        'MLLM_CRL_UPSTREAM_ROOT',
                        'VERL_UPSTREAM_ROOT',
                        'MINI_TRAINER_SRC_ROOT',
                    }
                },
                clear=True,
            ):
                env_map = install_runtime_context(
                    method_id='splitlora',
                    repo_root=repo_root,
                    benchmark_root=benchmark_root,
                )

            self.assertEqual(
                env_map['MLLM_CRL_UPSTREAM_ROOT'],
                str(mllm_crl_root),
            )

    def test_osft_upstream_accepts_workspace_verl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            osft_upstream = load_osft_upstream_module()
            workspace_root = Path(tmp_dir) / 'workspace'
            benchmark_root = workspace_root / 'continual-reasoning-gym'
            verl_root = workspace_root / 'verl'
            mllm_crl_root = workspace_root / 'mllm-crl'
            mini_trainer_root = workspace_root / 'mini_trainer' / 'src'
            benchmark_root.mkdir(parents=True)
            verl_root.mkdir(parents=True)
            mllm_crl_root.mkdir(parents=True)
            mini_trainer_root.mkdir(parents=True)

            original_sys_path = list(osft_upstream.sys.path)
            original_pythonpath = os.environ.get('PYTHONPATH')
            try:
                with mock.patch.object(
                    osft_upstream,
                    'BENCHMARK_ROOT',
                    benchmark_root,
                ), mock.patch.object(
                    osft_upstream,
                    'WORKSPACE_ROOT',
                    workspace_root,
                ), mock.patch.object(
                    osft_upstream,
                    'DEFAULT_MLLM_CRL_UPSTREAM_ROOT',
                    mllm_crl_root,
                ), mock.patch.object(
                    osft_upstream,
                    'DEFAULT_MINI_TRAINER_SRC_ROOT',
                    mini_trainer_root,
                ), mock.patch.dict(
                    os.environ,
                    {
                        key: value
                        for key, value in os.environ.items()
                        if key
                        not in {
                            'MLLM_CRL_UPSTREAM_ROOT',
                            'VERL_UPSTREAM_ROOT',
                            'MINI_TRAINER_SRC_ROOT',
                            'PYTHONPATH',
                        }
                    },
                    clear=True,
                ):
                    osft_upstream.ensure_upstream_paths()
                    pythonpath_entries = os.environ['PYTHONPATH'].split(':')
                    self.assertEqual(
                        os.environ['MLLM_CRL_UPSTREAM_ROOT'],
                        str(mllm_crl_root),
                    )
                    self.assertEqual(
                        os.environ['VERL_UPSTREAM_ROOT'],
                        str(verl_root),
                    )
                    self.assertEqual(
                        os.environ['MINI_TRAINER_SRC_ROOT'],
                        str(mini_trainer_root),
                    )
                    self.assertIn(str(verl_root), pythonpath_entries)
                    self.assertIn(str(mllm_crl_root), pythonpath_entries)
            finally:
                osft_upstream.sys.path[:] = original_sys_path
                if original_pythonpath is None:
                    os.environ.pop('PYTHONPATH', None)
                else:
                    os.environ['PYTHONPATH'] = original_pythonpath


if __name__ == '__main__':
    unittest.main()
