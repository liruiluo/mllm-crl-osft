from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

from continual_reasoning_gym.orchestration.launch import (
    LaunchPlan,
    OSFTLaunchConfig,
    build_adapter_train_command,
    current_workspace_experiment_artifacts_root,
)
from continual_reasoning_gym.core.adapters.osft.config import OSFTConfig
from continual_reasoning_gym.core.protocol import (
    build_canonical_protocol_reference,
)
from continual_reasoning_gym.integration.runtime_paths import (
    build_hydra_runtime_context,
    build_model_runtime_context,
)

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class OSFT8GPULongrunSettings:
    experiment_name: str
    repo_root: Path
    model_path: str = '/models/zhangguoxi/Qwen3-4B'
    task_config_relative: str = 'conf/task_config/crl_tasks_algorithmic.yaml'
    python_executable: str = '/usr/bin/python3'
    trainer_config_name: str = 'ppo_trainer'
    hydra_searchpath: str | None = None
    total_training_steps: int = 3000
    save_freq: int = 1000
    steps_per_task: int = 50
    max_task_stages: int = 60
    rollout_gpu_memory_utilization: float = 0.78
    train_batch_size: int = 8
    rollout_n: int = 2
    osft_rank_ratio: float = 0.5

    @property
    def run_root(self) -> Path:
        return (
            current_workspace_experiment_artifacts_root(self.repo_root)
            / 'runs_8gpu'
            / 'osft'
            / self.experiment_name
        )

    @property
    def task_config(self) -> Path:
        return self.repo_root / self.task_config_relative


def build_osft_8gpu_longrun_overrides(
    settings: OSFT8GPULongrunSettings,
) -> tuple[str, ...]:
    return (
        'data.max_prompt_length=512',
        'data.max_response_length=128',
        f'data.train_batch_size={settings.train_batch_size}',
        'algorithm.adv_estimator=grpo',
        'data.dataloader_num_workers=0',
        f'trainer.save_freq={settings.save_freq}',
        f'+crl.steps_per_task={settings.steps_per_task}',
        f'++crl.max_task_stages={settings.max_task_stages}',
        f'trainer.total_training_steps={settings.total_training_steps}',
        'actor_rollout_ref.model.use_shm=True',
        'actor_rollout_ref.actor.strategy=fsdp2',
        'actor_rollout_ref.actor.use_torch_compile=false',
        'actor_rollout_ref.ref.use_torch_compile=false',
        'actor_rollout_ref.actor.fsdp_config.param_offload=false',
        'actor_rollout_ref.actor.fsdp_config.optimizer_offload=false',
        'actor_rollout_ref.actor.fsdp_config.offload_policy=false',
        'actor_rollout_ref.actor.fsdp_config.use_orig_params=true',
        'actor_rollout_ref.actor.ppo_mini_batch_size=${data.train_batch_size}',
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1',
        'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2',
        'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2',
        'actor_rollout_ref.rollout.load_format=safetensors',
        'actor_rollout_ref.rollout.tensor_model_parallel_size=1',
        'actor_rollout_ref.rollout.name=vllm',
        f'actor_rollout_ref.rollout.n={settings.rollout_n}',
        'actor_rollout_ref.rollout.gpu_memory_utilization='
        f'{settings.rollout_gpu_memory_utilization}',
    )


def build_osft_8gpu_longrun_plan(
    settings: OSFT8GPULongrunSettings,
) -> LaunchPlan:
    repo_root = settings.repo_root
    hydra_searchpath = settings.hydra_searchpath
    if hydra_searchpath is None:
        repo_root_text = str(repo_root)
        if repo_root_text.startswith('/workspace/'):
            hydra_searchpath = 'file:///workspace/verl/verl/trainer/config'
    config = OSFTLaunchConfig(
        method_id='osft',
        experiment_name=settings.experiment_name,
        task_config=settings.task_config,
        model_path=settings.model_path,
        output_dir=settings.run_root,
        python_module='continual_reasoning_gym.core.adapters.osft.train',
        trainer_config_name=settings.trainer_config_name,
        hydra_searchpath=hydra_searchpath,
        project_name='continual_reasoning_gym_osft',
        osft=OSFTConfig(
            enabled=True,
            rank_ratio=settings.osft_rank_ratio,
        ),
        extra_overrides=build_osft_8gpu_longrun_overrides(settings),
    )
    overrides = config.hydra_overrides()
    command = build_adapter_train_command(
        method_id='osft',
        repo_root=repo_root,
        trainer_config_name=settings.trainer_config_name,
        hydra_overrides=overrides,
    )
    command[0] = settings.python_executable
    return LaunchPlan(
        method_id='osft',
        experiment_name=settings.experiment_name,
        repo_root=repo_root,
        run_root=settings.run_root,
        python_module='continual_reasoning_gym.core.adapters.osft.train',
        trainer_config_name=settings.trainer_config_name,
        command=command,
        hydra_overrides=overrides,
        source='render_osft_8gpu_longrun_launcher',
        protocol_reference=build_canonical_protocol_reference('osft'),
        runtime_context=(
            build_hydra_runtime_context(hydra_searchpath)
            | build_model_runtime_context(config.model_path)
        ),
    )


def render_osft_8gpu_longrun_launcher(
    plan: LaunchPlan,
    *,
    cuda_visible_devices: str = '0,1,2,3,4,5,6,7',
    hf_endpoint: str = 'https://hf-mirror.com',
) -> str:
    repo_root = str(plan.repo_root)
    experiment_name = plan.experiment_name
    run_root = str(plan.run_root)
    command = repr(plan.command)
    overrides = repr(plan.hydra_overrides)
    launch_manifest = repr(plan.manifest())
    return f"""import json, os, shlex, subprocess
from pathlib import Path

repo = Path({repo_root!r})
exp = {experiment_name!r}
run_root = Path({run_root!r})
for name in ('checkpoints', 'hydra', 'logs', 'manifests', 'metrics', 'eval'):
    (run_root / name).mkdir(parents=True, exist_ok=True)
log_path = run_root / 'logs' / 'train.log'
status_path = run_root / 'manifests' / 'run-status.json'
launch_path = run_root / 'manifests' / 'manual_launch.json'
cmd = {command}
overrides = {overrides}
launch = {launch_manifest}
launch_path.write_text(
    json.dumps(launch, indent=2, ensure_ascii=False) + '\\n'
)
status_path.write_text(
    json.dumps(
        {{'status': 'launching', 'experiment_name': exp}},
        indent=2,
        ensure_ascii=False,
    )
    + '\\n'
)
env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = {cuda_visible_devices!r}
env['PYTHONUNBUFFERED'] = '1'
env['HF_ENDPOINT'] = {hf_endpoint!r}
with open(log_path, 'ab', buffering=0) as log:
    proc = subprocess.Popen(
        cmd,
        cwd=str(repo),
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )
status_path.write_text(
    json.dumps(
        {{
            'status': 'running',
            'experiment_name': exp,
            'pid': proc.pid,
            'log_path': str(log_path),
        }},
        indent=2,
        ensure_ascii=False,
    )
    + '\\n'
)
print(
    json.dumps(
        {{
            'pid': proc.pid,
            'experiment_name': exp,
            'log_path': str(log_path),
            'run_root': str(run_root),
        }},
        ensure_ascii=False,
    )
)
"""


def render_followup_watcher(
    *,
    current_experiment_name: str,
    next_launcher_path: Path,
    repo_root: Path,
) -> str:
    current_run_root = (
        current_workspace_experiment_artifacts_root(repo_root)
        / 'runs_8gpu'
        / 'osft'
        / current_experiment_name
    )
    status_path = current_run_root / 'manifests' / 'run-status.json'
    return f"""#!/usr/bin/env bash
set -euo pipefail
status_file={status_path}
while [ ! -f "$status_file" ]; do sleep 120; done
pid=$(python3 - <<'PY'
import json
from pathlib import Path
path = Path({str(status_path)!r})
print(json.loads(path.read_text()).get('pid', ''))
PY
)
while kill -0 "$pid" 2>/dev/null; do sleep 120; done
python3 {str(next_launcher_path)!r}
"""


def build_followup_pairs(
    experiment_names: list[str] | tuple[str, ...],
    *,
    watch_current_experiment: str | None = None,
) -> list[tuple[str, str]]:
    experiments = [str(item) for item in experiment_names if str(item).strip()]
    if not experiments:
        return []
    pairs: list[tuple[str, str]] = []
    if watch_current_experiment:
        pairs.append((watch_current_experiment, experiments[0]))
    pairs.extend(pairwise(experiments))
    return pairs
