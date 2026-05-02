from __future__ import annotations

from dataclasses import dataclass
import importlib
from types import MappingProxyType


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    family: str
    implementation_source: str
    note: str
    train_module: str | None = None
    runner_module: str | None = None
    eval_support_module: str | None = None
    requires_mini_trainer_src: bool = False
    default_repo_relative: str | None = None
    eval_kind: str | None = None


METHOD_SPECS = (
    MethodSpec(
        method_id='vanilla',
        family='无方法基线',
        implementation_source='crg/main',
        note=(
            '不叠加 benchmark-owned 算法改动的 '
            'script-backed continual RL baseline'
        ),
        train_module='continual_reasoning_gym.core.adapters.vanilla.train',
        runner_module='continual_reasoning_gym.data.reasoning_gym_runner',
        eval_support_module='continual_reasoning_gym.core.adapters.vanilla.eval_support',
        eval_kind='checkpoint_cl_local',
    ),
    MethodSpec(
        method_id='splitlora',
        family='参数隔离/更新隔离',
        implementation_source='8gpu splitlora snapshot',
        note='大模型 LoRA 子空间拆分与任务隔离',
        train_module='continual_reasoning_gym.core.adapters.splitlora.train',
        runner_module='continual_reasoning_gym.core.adapters.splitlora.task_runner',
        eval_support_module='continual_reasoning_gym.core.adapters.splitlora.eval_support',
        eval_kind='checkpoint_cl_local',
    ),
    MethodSpec(
        method_id='osft',
        family='参数隔离/更新隔离',
        implementation_source='4npu osft snapshot',
        note='大模型更新空间保护方法',
        train_module='continual_reasoning_gym.core.adapters.osft.train',
        runner_module='continual_reasoning_gym.core.adapters.osft.task_runner',
        requires_mini_trainer_src=True,
        eval_kind='osft_offline_hf',
    ),
    MethodSpec(
        method_id='ewc',
        family='正则化/参数巩固',
        implementation_source='crg/main',
        note='经典参数重要性约束基线',
        train_module='continual_reasoning_gym.core.adapters.ewc.train',
        runner_module='continual_reasoning_gym.core.adapters.ewc.task_runner',
        eval_kind='checkpoint_cl_local',
    ),
    MethodSpec(
        method_id='redo',
        family='重置',
        implementation_source='crg/main',
        note='直接重置/回收神经元',
        train_module='continual_reasoning_gym.core.adapters.redo.train',
        runner_module='continual_reasoning_gym.core.adapters.redo.task_runner',
        eval_support_module='continual_reasoning_gym.core.adapters.redo.eval_support',
        eval_kind='checkpoint_cl_local',
    ),
    MethodSpec(
        method_id='fire',
        family='重置',
        implementation_source='crg/main',
        note='带正交约束的重置方法',
        train_module='continual_reasoning_gym.core.adapters.fire.train',
        runner_module='continual_reasoning_gym.core.adapters.fire.task_runner',
        eval_support_module='continual_reasoning_gym.core.adapters.fire.eval_support',
        eval_kind='checkpoint_cl_local',
    ),
    MethodSpec(
        method_id='muon',
        family='优化器',
        implementation_source='crg/main',
        note=(
            'Muon 优化器路线 '
            '(benchmark-layer config-native optimizer import)'
        ),
        train_module='continual_reasoning_gym.core.adapters.muon.train',
        runner_module='continual_reasoning_gym.data.reasoning_gym_runner',
        eval_support_module='continual_reasoning_gym.core.adapters.muon.eval_support',
        eval_kind='checkpoint_cl_local',
    ),
    MethodSpec(
        method_id='prompt_replay',
        family='经验重放',
        implementation_source='crg/main + prompt replay runtime',
        note=(
            'GRPO / RLVR 下的 prompt replay 基线 '
            '(benchmark-layer sampler + payload cache)'
        ),
        train_module='continual_reasoning_gym.core.adapters.prompt_replay.train',
        runner_module='continual_reasoning_gym.core.adapters.prompt_replay.task_runner',
        eval_support_module='continual_reasoning_gym.core.adapters.prompt_replay.eval_support',
        eval_kind='checkpoint_cl_local',
    ),
)


def build_method_indexes(
    method_specs: tuple[MethodSpec, ...],
) -> tuple[
    MappingProxyType[str, MethodSpec],
    MappingProxyType[str, tuple[str, ...]],
]:
    method_specs_by_id: dict[str, MethodSpec] = {}
    method_ids_by_family: dict[str, list[str]] = {}
    for spec in method_specs:
        if spec.method_id in method_specs_by_id:
            raise ValueError(
                f'duplicate method_id detected: {spec.method_id!r}'
            )
        method_specs_by_id[spec.method_id] = spec
        method_ids_by_family.setdefault(spec.family, []).append(spec.method_id)
    return (
        MappingProxyType(method_specs_by_id),
        MappingProxyType(
            {
                family: tuple(method_ids)
                for family, method_ids in method_ids_by_family.items()
            }
        ),
    )


METHOD_SPECS_BY_ID, METHOD_IDS_BY_FAMILY_INDEX = build_method_indexes(
    METHOD_SPECS
)


def method_ids_by_family() -> dict[str, list[str]]:
    return {
        family: list(method_ids)
        for family, method_ids in METHOD_IDS_BY_FAMILY_INDEX.items()
    }


def method_spec_map() -> dict[str, MethodSpec]:
    return dict(METHOD_SPECS_BY_ID)


def resolve_runner_module_name(method_id: str) -> str:
    spec = METHOD_SPECS_BY_ID[method_id]
    if spec.runner_module is None:
        raise ValueError(
            f'missing runner_module for method_id={method_id!r}'
        )
    return spec.runner_module


def resolve_train_module_name(method_id: str) -> str:
    spec = METHOD_SPECS_BY_ID[method_id]
    if spec.train_module is None:
        raise ValueError(
            f'missing train_module for method_id={method_id!r}'
        )
    return spec.train_module


def load_eval_support_module(method_id: str):
    spec = METHOD_SPECS_BY_ID[method_id]
    if spec.eval_support_module is None:
        return None
    return importlib.import_module(spec.eval_support_module)


def requires_mini_trainer_src(method_id: str) -> bool:
    return bool(METHOD_SPECS_BY_ID[method_id].requires_mini_trainer_src)
