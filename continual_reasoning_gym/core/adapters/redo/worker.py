from __future__ import annotations

import contextlib

try:
    from torch.distributed.fsdp import FullyShardedDataParallel
except ModuleNotFoundError:  # pragma: no cover
    FullyShardedDataParallel = None

from continual_reasoning_gym.core.mechanisms.reset.redo import (
    RedoConfig,
    apply_redo_reset_from_masks,
    build_redo_masks,
    build_redo_target_blocks,
    capture_redo_scores,
    extract_model_inputs,
    move_model_inputs_to_device,
)

try:
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker
except ImportError:  # pragma: no cover
    Dispatch = None
    register = None
    AsyncActorRolloutRefWorker = object


if Dispatch is not None:

    class REDOActorRolloutRefWorker(AsyncActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def init_model(self):
            super().init_model()
            self.redo_config = RedoConfig.from_mapping(
                self.config.get('redo', {})
            )

        def redo_actor_model(self):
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

        def redo_forward_module(self):
            actor_module_fsdp = getattr(self, 'actor_module_fsdp', None)
            if actor_module_fsdp is not None:
                return actor_module_fsdp
            actor_module = getattr(self, 'actor_module', None)
            if actor_module is None:
                raise ValueError('redo missing actor module')
            return actor_module

        def redo_param_context(self):
            actor_module_fsdp = getattr(self, 'actor_module_fsdp', None)
            if (
                actor_module_fsdp is None
                or FullyShardedDataParallel is None
            ):
                return contextlib.nullcontext()
            if isinstance(actor_module_fsdp, FullyShardedDataParallel):
                return self.redo_full_param_context(actor_module_fsdp)
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def redo_full_param_context(self, actor_module_fsdp):
            load_on_entry = self.redo_fsdp_param_offload_enabled()
            if load_on_entry:
                from verl.utils.fsdp_utils import (
                    load_fsdp_model_to_gpu,
                    offload_fsdp_model_to_cpu,
                )

                load_fsdp_model_to_gpu(actor_module_fsdp)
            try:
                with FullyShardedDataParallel.summon_full_params(
                    actor_module_fsdp,
                    writeback=True,
                    recurse=True,
                    offload_to_cpu=False,
                ):
                    yield
            finally:
                if load_on_entry:
                    offload_fsdp_model_to_cpu(actor_module_fsdp)

        def redo_fsdp_param_offload_enabled(self) -> bool:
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

        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def apply_redo_task_switch(
            self,
            previous_task: str,
            current_task: str,
            batch,
        ) -> dict[str, object] | None:
            if not getattr(self, '_is_actor', False):
                return None
            actor_model = self.redo_actor_model()
            if actor_model is None:
                return {
                    'applied': False,
                    'reason': 'missing actor model',
                    'previous_task': previous_task,
                    'current_task': current_task,
                }
            targets = build_redo_target_blocks(actor_model)
            model_inputs = extract_model_inputs(
                batch,
                max_examples=self.redo_config.calibration_examples,
            )
            device = next(actor_model.parameters()).device
            model_inputs = move_model_inputs_to_device(
                model_inputs,
                device=device,
            )
            activations = capture_redo_scores(
                self.redo_forward_module(),
                targets,
                model_inputs,
            )
            masks = build_redo_masks(activations, tau=self.redo_config.tau)
            with self.redo_param_context():
                summary = apply_redo_reset_from_masks(
                    actor_model=actor_model,
                    optimizer=self.actor_optimizer,
                    config=self.redo_config,
                    masks=masks,
                )
            summary['previous_task'] = previous_task
            summary['current_task'] = current_task
            if getattr(self, 'rank', 0) == 0:
                print(
                    f'[REDO] task switch '
                    f'{previous_task} -> {current_task}: {summary}'
                )
            return summary

else:

    class REDOActorRolloutRefWorker:  # pragma: no cover
        pass
