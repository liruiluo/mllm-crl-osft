from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    family: str
    implementation_source: str
    note: str


METHOD_SPECS = (
    MethodSpec(
        method_id='splitlora',
        family='参数隔离/更新隔离',
        implementation_source='8gpu splitlora snapshot',
        note='大模型 LoRA 子空间拆分与任务隔离',
    ),
    MethodSpec(
        method_id='osft',
        family='参数隔离/更新隔离',
        implementation_source='4npu osft snapshot',
        note='大模型更新空间保护方法',
    ),
    MethodSpec(
        method_id='ewc',
        family='正则化/参数巩固',
        implementation_source='crg/main',
        note='经典参数重要性约束基线',
    ),
    MethodSpec(
        method_id='redo',
        family='重置',
        implementation_source='crg/main',
        note='直接重置/回收神经元',
    ),
    MethodSpec(
        method_id='fire',
        family='重置',
        implementation_source='crg/main',
        note='带正交约束的重置方法',
    ),
    MethodSpec(
        method_id='muon',
        family='优化器',
        implementation_source='crg/main',
        note='以 Muon 为代表的优化器路线',
    ),
    MethodSpec(
        method_id='prompt_replay',
        family='经验重放',
        implementation_source='crg/main',
        note='GRPO / RLVR 下的 prompt replay 基线',
    ),
)


def method_ids_by_family() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for spec in METHOD_SPECS:
        groups.setdefault(spec.family, []).append(spec.method_id)
    return groups
