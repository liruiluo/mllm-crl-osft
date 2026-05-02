"""SplitLoRA-aware worker implementations."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field

from continual_reasoning_gym.core.adapters.splitlora.checkpoint import (
    load_runtime_state,
    prime_runtime_state,
    save_runtime_state,
)
from continual_reasoning_gym.core.adapters.splitlora.model import (
    describe_splitlora_model,
    is_peft_model,
    summarize_layer_summaries,
    transition_task,
)
from continual_reasoning_gym.core.adapters.splitlora.peft_patch import (
    enable_splitlora,
    prime_model_config_for_splitlora,
    resolve_splitlora_config,
    splitlora_is_enabled,
)
from continual_reasoning_gym.core.adapters.splitlora.sync_debug import (
    install_splitlora_sync_debug_hooks,
)

try:
    from torch.distributed.fsdp import FullyShardedDataParallel
except Exception:  # pragma: no cover
    FullyShardedDataParallel = None


@dataclass(frozen=True)
class WorkerBootstrapPlan:
    """Describes where SplitLoRA patching should happen in upstream workers."""

    patch_before_init_model: bool = True
    patch_targets: tuple[str, ...] = field(
        default_factory=lambda: (
            'peft.get_peft_model',
            'verl.workers.fsdp_workers.get_peft_model',
        )
    )
    rationale: str = (
        'Mirror the upstream feat/moe-lora branch: patch the PEFT injection '
        'path before worker model initialization.'
    )


try:
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
except ImportError:  # pragma: no cover
    Dispatch = None
    register = None
    AsyncActorRolloutRefWorker = object


if Dispatch is not None:

    class SplitLoRAActorRolloutRefWorker(AsyncActorRolloutRefWorker):
        """Actor/ref worker that enables SplitLoRA before model injection."""

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def init_model(self):
            splitlora_config = prime_model_config_for_splitlora(
                self.config.model
            )
            if splitlora_config is not None:
                install_splitlora_sync_debug_hooks()
                self._lora_rank = splitlora_config.rank
                self._is_lora = True
                enable_splitlora(self.config.model)
            super().init_model()

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def activate_splitlora_task(
            self,
            task_name: str,
        ) -> dict[str, object] | None:
            actor_model = self.splitlora_actor_model()
            splitlora_config = resolve_splitlora_config(self.config.model)
            if actor_model is None or splitlora_config is None:
                return None
            if not is_peft_model(actor_model):
                return None
            with self.splitlora_param_context():
                payload = transition_task(
                    actor_model,
                    task_name=task_name,
                    config=splitlora_config,
                )
            finalized_previous_task = payload.get(
                'finalized_previous_task'
            )
            if finalized_previous_task is not None and hasattr(
                self,
                'base_sync_done',
            ):
                self.base_sync_done = False
                if getattr(self, 'rank', 0) == 0:
                    print(
                        '[SplitLoRA] reset rollout base sync after '
                        f'finalizing {finalized_previous_task}'
                    )
            if getattr(self, 'rank', 0) == 0:
                finalized_summary = summarize_layer_summaries(
                    payload.get('finalized_layers')
                )
                if finalized_summary is not None:
                    print(
                        '[SplitLoRA] finalized task '
                        f"{payload['finalized_previous_task']} -> "
                        f"{payload['task_name']}: {finalized_summary}"
                    )
            return payload

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def describe_splitlora(self) -> dict[str, object]:
            actor_model = self.splitlora_actor_model()
            if actor_model is None:
                return {
                    'enabled': False,
                    'reason': 'actor model not initialized',
                }
            with self.splitlora_param_context():
                return describe_splitlora_model(actor_model)

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def save_checkpoint(
            self,
            local_path,
            hdfs_path=None,
            global_step=0,
            max_ckpt_to_keep=None,
        ):
            super().save_checkpoint(
                local_path=local_path,
                hdfs_path=hdfs_path,
                global_step=global_step,
                max_ckpt_to_keep=max_ckpt_to_keep,
            )
            actor_model = self.splitlora_actor_model()
            if (
                actor_model is None
                or not splitlora_is_enabled(self.config.model)
            ):
                return
            with self.splitlora_param_context():
                if self.rank == 0:
                    save_runtime_state(
                        os.path.join(local_path, 'splitlora_state.json'),
                        actor_model,
                    )

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def load_checkpoint(
            self,
            local_path,
            hdfs_path=None,
            del_local_after_load=False,  # noqa: FBT002
        ):
            actor_model = self.splitlora_actor_model()
            state_path = None
            if local_path is not None:
                state_path = os.path.join(local_path, 'splitlora_state.json')
            if (
                actor_model is not None
                and state_path is not None
                and splitlora_is_enabled(self.config.model)
                and os.path.exists(state_path)
            ):
                prime_runtime_state(state_path, actor_model)

            super().load_checkpoint(
                local_path=local_path,
                hdfs_path=hdfs_path,
                del_local_after_load=del_local_after_load,
            )
            if actor_model is None or state_path is None:
                return
            if (
                splitlora_is_enabled(self.config.model)
                and os.path.exists(state_path)
            ):
                load_runtime_state(state_path, actor_model)

        def splitlora_actor_model(self):
            actor_module = getattr(self, 'actor_module', None)
            if actor_module is not None:
                return actor_module

            actor_module_fsdp = getattr(self, 'actor_module_fsdp', None)
            if actor_module_fsdp is None:
                return None
            return getattr(
                actor_module_fsdp,
                '_fsdp_wrapped_module',
                actor_module_fsdp,
            )

        def splitlora_param_context(self):
            actor_module_fsdp = getattr(self, 'actor_module_fsdp', None)
            if actor_module_fsdp is None:
                return contextlib.nullcontext()
            try:
                if (
                    FullyShardedDataParallel is not None
                    and isinstance(
                        actor_module_fsdp,
                        FullyShardedDataParallel,
                    )
                ):
                    # SplitLoRA task transitions mutate adapter state but do
                    # not need full model parameters resident on GPU. Keeping
                    # the summon on CPU avoids stage-boundary OOM spikes on
                    # full-precision gathers.
                    return FullyShardedDataParallel.summon_full_params(
                        actor_module_fsdp,
                        writeback=True,
                        recurse=True,
                        offload_to_cpu=True,
                    )
            except Exception:
                return contextlib.nullcontext()
            return contextlib.nullcontext()

        def splitlora_fsdp_param_offload_enabled(self) -> bool:
            config = getattr(self, 'config', None)
            if config is None:
                return False
            actor_config = getattr(config, 'actor', None)
            if actor_config is None and hasattr(config, 'get'):
                actor_config = config.get('actor')
            if actor_config is None:
                return False

            fsdp_config = getattr(actor_config, 'fsdp_config', None)
            if fsdp_config is None and hasattr(actor_config, 'get'):
                fsdp_config = actor_config.get('fsdp_config')
            if fsdp_config is None:
                return False

            if hasattr(fsdp_config, 'get'):
                return bool(fsdp_config.get('param_offload', False))
            return bool(getattr(fsdp_config, 'param_offload', False))

else:

    class SplitLoRAActorRolloutRefWorker:  # pragma: no cover
        pass
