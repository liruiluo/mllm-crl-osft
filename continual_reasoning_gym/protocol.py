from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StageIncrementalProtocol:
    task_stream_name: str
    stage_count: int
    measures_current_task_score: bool = True
    measures_acc: bool = True
    measures_bwt: bool = True
    measures_fwt: bool = True
    measures_base_forgetting: bool = True
    measures_cost: bool = True
