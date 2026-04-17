from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BaseProbeTask:
    task_id: str
    capability: str
    source: str = "RL's Razor"


BASE_PROBE_TASKS = (
    BaseProbeTask('hellaswag', '常识推断'),
    BaseProbeTask('truthfulqa', '真实性'),
    BaseProbeTask('mmlu', '通识知识'),
    BaseProbeTask('ifeval', '指令遵循'),
    BaseProbeTask('winogrande', '代词消解'),
    BaseProbeTask('humaneval', '代码能力'),
)
