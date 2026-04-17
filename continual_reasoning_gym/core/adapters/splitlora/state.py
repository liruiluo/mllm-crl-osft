"""Task-aware adapter state tracking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AdapterSlot:
    task_name: str
    adapter_name: str
    task_index: int
    trainable: bool = True
    initialized: bool = False
    finalized: bool = False


@dataclass
class TaskAdapterState:
    slots: dict[str, AdapterSlot] = field(default_factory=dict)
    active_task: str | None = None

    def ensure_task(
        self,
        task_name: str,
        adapter_name: str | None = None,
    ) -> AdapterSlot:
        if task_name not in self.slots:
            if adapter_name is None:
                adapter_name = f'task_{len(self.slots)}'
            self.slots[task_name] = AdapterSlot(
                task_name=task_name,
                adapter_name=adapter_name,
                task_index=len(self.slots),
            )
        elif (
            adapter_name is not None
            and self.slots[task_name].adapter_name != adapter_name
        ):
            raise ValueError(
                f'Task {task_name!r} is already bound to adapter '
                f'{self.slots[task_name].adapter_name!r}, '
                f'got {adapter_name!r}.'
            )
        return self.slots[task_name]

    def next_adapter_name(self, prefix: str = 'task_') -> str:
        used_adapter_names = {
            slot.adapter_name for slot in self.slots.values()
        }
        adapter_index = 0
        while True:
            candidate = f'{prefix}{adapter_index}'
            if candidate not in used_adapter_names and candidate != 'default':
                return candidate
            adapter_index += 1

    def activate(self, task_name: str) -> AdapterSlot:
        slot = self.ensure_task(task_name)
        self.active_task = task_name
        return slot

    def freeze_inactive(self) -> None:
        for task_name, slot in self.slots.items():
            slot.trainable = task_name == self.active_task

    def adapter_for_task(self, task_name: str) -> str:
        return self.ensure_task(task_name).adapter_name

    def mark_initialized(self, task_name: str) -> AdapterSlot:
        slot = self.ensure_task(task_name)
        slot.initialized = True
        slot.finalized = False
        return slot

    def mark_finalized(self, task_name: str) -> AdapterSlot:
        slot = self.ensure_task(task_name)
        slot.finalized = True
        return slot

    def to_dict(self) -> dict[str, object]:
        return {
            'active_task': self.active_task,
            'slots': {
                task_name: {
                    'task_name': slot.task_name,
                    'adapter_name': slot.adapter_name,
                    'task_index': slot.task_index,
                    'trainable': slot.trainable,
                    'initialized': slot.initialized,
                    'finalized': slot.finalized,
                }
                for task_name, slot in self.slots.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> TaskAdapterState:
        raw_slots = payload.get('slots', {})
        state = cls()
        for task_name, slot_payload in raw_slots.items():
            assert isinstance(slot_payload, dict)
            state.slots[str(task_name)] = AdapterSlot(
                task_name=str(slot_payload['task_name']),
                adapter_name=str(slot_payload['adapter_name']),
                task_index=int(
                    slot_payload.get('task_index', len(state.slots))
                ),
                trainable=bool(slot_payload['trainable']),
                initialized=bool(slot_payload.get('initialized', False)),
                finalized=bool(slot_payload.get('finalized', False)),
            )
        active_task = payload.get('active_task')
        state.active_task = None if active_task is None else str(active_task)
        return state
