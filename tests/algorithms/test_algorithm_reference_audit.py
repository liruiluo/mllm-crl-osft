from __future__ import annotations

import contextlib
import copy
import heapq
import importlib
import math
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

from continual_reasoning_gym.core.mechanisms.replay.prompt_replay import (
    PromptReplayDataset,
    PromptReplaySampler,
    build_prompt_key,
)

MATRIX_NDIM = 2
CONV_KERNEL_NDIM = 4
DIST_WORLD_SIZE = 2

if torch is not None:
    import torch.distributed as dist
    from torch.distributed.fsdp import (
        FullOptimStateDictConfig,
        FullStateDictConfig,
        StateDictType,
    )

    from continual_reasoning_gym.core.mechanisms.optim.muon import Muon, muon_update
    from continual_reasoning_gym.core.mechanisms.regularization.ewc import (
        EWCConfig,
        OnlineEWCState,
    )
    from continual_reasoning_gym.core.mechanisms.reset.fire import (
        FIREConfig,
        apply_fire_reset,
        newton_schulz_orthogonalize,
    )
    from continual_reasoning_gym.core.mechanisms.reset.redo import (
        RedoConfig,
        apply_redo_reset_from_masks,
        build_redo_masks,
    )
    from continual_reasoning_gym.core.adapters.splitlora.layer import SplitLoRALinear
    from continual_reasoning_gym.core.adapters.splitlora.utils import compute_splitlora_basis


def as_step_int(step) -> int:
    if hasattr(step, 'item'):
        return int(step.item())
    return int(step)


def reference_fire_newton_schulz(matrix, *, num_iters: int):
    assert matrix.ndim == MATRIX_NDIM
    do_transpose = matrix.size(1) > matrix.size(0)
    working = matrix.T if do_transpose else matrix
    working = working / working.norm()
    for _ in range(num_iters):
        gram = working.T @ working
        working = 1.5 * working - 0.5 * working @ gram
    return working.T if do_transpose else working


def reference_zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    *,
    steps: int,
) -> torch.Tensor:
    x = grad.to(dtype=torch.bfloat16)
    if grad.size(-2) > grad.size(-1):
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        quintic = -4.7750 * gram + 2.0315 * gram @ gram
        x = 3.4445 * x + quintic @ x
    if grad.size(-2) > grad.size(-1):
        x = x.mT
    return x


def reference_muon_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    *,
    beta: float,
    ns_steps: int,
    nesterov: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    next_buffer = beta * momentum_buffer + (1 - beta) * grad
    if nesterov:
        update = (1 - beta) * grad + beta * next_buffer
    else:
        update = next_buffer
    if update.ndim == CONV_KERNEL_NDIM:
        update = update.view(len(update), -1)
    update = reference_zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= math.sqrt(max(1.0, update.size(-2) / update.size(-1)))
    return update.to(dtype=grad.dtype), next_buffer


def reference_adam_update(
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    step: int,
    betas: tuple[float, float],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    beta1, beta2 = betas
    next_exp_avg = beta1 * exp_avg + (1 - beta1) * grad
    next_exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad.square()
    bias_corrected_avg = next_exp_avg / (1 - beta1**step)
    bias_corrected_avg_sq = next_exp_avg_sq / (1 - beta2**step)
    update = bias_corrected_avg / (bias_corrected_avg_sq.sqrt() + eps)
    return update.to(dtype=grad.dtype), next_exp_avg, next_exp_avg_sq


if torch is not None:

    class ToyMixedMuonModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(3, 2)
            self.linear = torch.nn.Linear(2, 2, bias=True)
            self.lm_head = torch.nn.Linear(2, 3, bias=False)


def initialize_toy_mixed_muon_model(model) -> None:
    with torch.no_grad():
        model.embed.weight.copy_(
            torch.tensor(
                [[0.1, -0.2], [0.3, 0.4], [-0.5, 0.2]],
                dtype=torch.float32,
            )
        )
        model.linear.weight.copy_(
            torch.tensor(
                [[0.7, -0.1], [0.2, 0.9]],
                dtype=torch.float32,
            )
        )
        model.linear.bias.copy_(
            torch.tensor([0.05, -0.15], dtype=torch.float32)
        )
        model.lm_head.weight.copy_(
            torch.tensor(
                [[0.2, 0.1], [-0.3, 0.4], [0.5, -0.6]],
                dtype=torch.float32,
            )
        )


def build_toy_mixed_muon_optimizer(model):
    return Muon(
        model.named_parameters(),
        lr=0.05,
        weight_decay=0.1,
        betas=(0.8, 0.9),
        momentum=0.85,
        nesterov=True,
        ns_steps=2,
        adamw_lr_ratio=0.5,
        adamw_weight_decay_ratio=0.25,
    )


def build_toy_mixed_muon_grads():
    grads_step1 = {
        'linear.weight': torch.tensor(
            [[0.6, -0.2], [0.1, 0.4]],
            dtype=torch.float32,
        ),
        'linear.bias': torch.tensor([0.3, -0.5], dtype=torch.float32),
        'embed.weight': torch.tensor(
            [[0.2, -0.1], [0.0, 0.5], [-0.4, 0.3]],
            dtype=torch.float32,
        ),
        'lm_head.weight': torch.tensor(
            [[0.1, 0.2], [-0.3, 0.6], [0.2, -0.4]],
            dtype=torch.float32,
        ),
    }
    grads_step2 = {
        'linear.weight': torch.tensor(
            [[-0.2, 0.3], [0.5, -0.1]],
            dtype=torch.float32,
        ),
        'linear.bias': torch.tensor([-0.4, 0.2], dtype=torch.float32),
        'embed.weight': torch.tensor(
            [[-0.1, 0.4], [0.3, -0.2], [0.1, 0.2]],
            dtype=torch.float32,
        ),
        'lm_head.weight': torch.tensor(
            [[-0.2, 0.1], [0.4, -0.5], [0.3, 0.2]],
            dtype=torch.float32,
        ),
    }
    return grads_step1, grads_step2


def apply_named_grads(model, grads) -> None:
    for name, parameter in model.named_parameters():
        parameter.grad = grads[name].clone()


def load_osft_worker_module():
    try:
        return importlib.import_module(
            'continual_reasoning_gym.core.adapters.osft.workers_fsdp'
        )
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(
            'OSFT worker math audit requires torch-backed upstream runtime: '
            f'{exc}'
        ) from exc


def load_osft_worker_math_symbols():
    worker_module = load_osft_worker_module()
    return (
        worker_module.create_svd_dict,
        worker_module.mini_trainer_osft_utils.reconstruct_weight_matrix,
        worker_module.mini_trainer_osft_utils.project_gradient_to_orthogonal_space,
    )


if torch is not None:

    class OSFTAuditToyBaseModel(torch.nn.Module):
        def __init__(self, config, **kwargs) -> None:
            super().__init__()
            del kwargs
            self.config = config
            self.dtype = torch.float32
            self.linear = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.linear.weight.copy_(
                    torch.tensor(
                        [
                            [3.0, 1.0, 0.0],
                            [0.0, 2.0, 1.0],
                            [1.0, 0.0, 2.0],
                        ],
                        dtype=torch.float32,
                    )
                )

        def forward(self, input_ids=None, **kwargs):
            inputs = input_ids if input_ids is not None else kwargs['x']
            return self.linear(inputs)


    def build_osft_toy_model_class(osft_utils):
        return osft_utils.create_osft_model_class(OSFTAuditToyBaseModel)


    def snapshot_optimizer_state(optimizer):
        snapshots = []
        for group in optimizer.param_groups:
            for parameter in group['params']:
                state = optimizer.state[parameter]
                snapshots.append(
                    {
                        key: (
                            value.detach().cpu().clone()
                            if torch.is_tensor(value)
                            else value
                        )
                        for key, value in state.items()
                    }
                )
        return snapshots


    def snapshot_osft_factors(actor_module):
        svd_dict = actor_module.get_svd_dict_for_module(actor_module.linear)
        return {
            key: value.detach().cpu().clone()
            for key, value in svd_dict.items()
            if torch.is_tensor(value)
        }


    def has_zero_osft_placeholder(actor_module):
        svd_dict = actor_module.get_svd_dict_for_module(actor_module.linear)
        return all(
            torch.equal(svd_dict[name], torch.zeros_like(svd_dict[name]))
            for name in ('U_high', 'S_high', 'V_high')
        )


    def prepare_lazy_osft_resume_actor(actor_module):
        actor_module._pre_fsdp2_wrap_initialize_lazy_osft()
        actor_module._pre_fsdp2_wrap_synchronize_buffers()
        return actor_module


def run_distributed_osft_resume_worker(
    rank: int,
    world_size: int,
    init_method: str,
    queue,
) -> None:
    try:
        worker_module = load_osft_worker_module()

        class FakeRegistrySpec(SimpleNamespace):
            pass

        class FakeActorModule(torch.nn.Module):
            def __init__(self, weight: torch.Tensor) -> None:
                super().__init__()
                self.requires_fsdp2_initialization = True
                self.initialized = False
                self.upcast_dtype = torch.float32
                self.osft_config = {'weight': 1}
                self.orig_param_registry = {
                    'weight': FakeRegistrySpec(role='osft_target')
                }
                self.osft_paramspec_registry = {
                    'weight': FakeRegistrySpec(
                        U_high='u_high',
                        S_high='s_high',
                        V_high='v_high',
                        U_low='u_low',
                        S_low='s_low',
                        V_low='v_low',
                    )
                }
                self._original_state = (
                    {'weight': weight.clone()} if rank == 0 else {}
                )
                self.synced_keys = None
                self.register_buffer(
                    'u_high',
                    torch.zeros(weight.size(0), 1),
                )
                self.register_buffer(
                    's_high',
                    torch.zeros(1),
                )
                self.register_buffer(
                    'v_high',
                    torch.zeros(1, weight.size(1)),
                )
                self.register_parameter(
                    'u_low',
                    torch.nn.Parameter(
                        torch.zeros(weight.size(0), weight.size(1) - 1)
                    ),
                )
                self.register_parameter(
                    's_low',
                    torch.nn.Parameter(torch.zeros(weight.size(1) - 1)),
                )
                self.register_parameter(
                    'v_low',
                    torch.nn.Parameter(
                        torch.zeros(weight.size(1) - 1, weight.size(1))
                    ),
                )

            def eject_og_state_dict(self):
                state_dict = self._original_state
                self._original_state = {}
                return state_dict

            def post_fsdp2_wrap_synchronize_state_dict_across_procs(
                self,
                _module,
                state_dict,
            ) -> None:
                self.synced_keys = sorted(state_dict)

            def mark_fsdp2_initialized(self) -> None:
                self.requires_fsdp2_initialization = False
                self.initialized = True

        dist.init_process_group(
            backend='gloo',
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        try:
            weight = torch.tensor(
                [
                    [3.0, 1.0, 0.0],
                    [0.0, 2.0, 1.0],
                    [1.0, 0.0, 2.0],
                ],
                dtype=torch.float32,
            )
            expected_actor = FakeActorModule(weight)
            expected = (
                worker_module.build_placeholder_osft_state_dict(
                    expected_actor,
                    {'weight': weight.clone()},
                )
                if rank == 0
                else None
            )
            actor = FakeActorModule(weight)
            materialized = (
                worker_module.materialize_lazy_osft_actor_for_resume(actor)
            )
            gathered_expected = [None for _ in range(world_size)]
            dist.all_gather_object(gathered_expected, expected)
            shared_expected = next(
                item for item in gathered_expected if item is not None
            )
            queue.put(
                {
                    'rank': rank,
                    'initialized': materialized.initialized,
                    'u_high': materialized.u_high.detach().cpu().tolist(),
                    's_high': materialized.s_high.detach().cpu().tolist(),
                    'v_high': materialized.v_high.detach().cpu().tolist(),
                    'u_low': materialized.u_low.detach().cpu().tolist(),
                    's_low': materialized.s_low.detach().cpu().tolist(),
                    'v_low': materialized.v_low.detach().cpu().tolist(),
                    'expected_u_high': shared_expected[
                        'u_high'
                    ].detach().cpu().tolist(),
                    'expected_s_high': shared_expected[
                        's_high'
                    ].detach().cpu().tolist(),
                    'expected_v_high': shared_expected[
                        'v_high'
                    ].detach().cpu().tolist(),
                    'expected_u_low': shared_expected[
                        'u_low'
                    ].detach().cpu().tolist(),
                    'expected_s_low': shared_expected[
                        's_low'
                    ].detach().cpu().tolist(),
                    'expected_v_low': shared_expected[
                        'v_low'
                    ].detach().cpu().tolist(),
                }
            )
        finally:
            dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        queue.put({'rank': rank, 'error': repr(exc)})


def run_distributed_osft_realmodel_sharded_roundtrip(
    rank: int,
    world_size: int,
    init_method: str,
    queue,
) -> None:
    try:
        worker_module = load_osft_worker_module()
        device = torch.device(f'cuda:{rank}')
        torch.cuda.set_device(device)
        osft_utils = worker_module.mini_trainer_osft_utils
        osft_model_class = build_osft_toy_model_class(osft_utils)

        dist.init_process_group(
            'nccl',
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        try:
            actor = osft_model_class(
                config=SimpleNamespace(),
                osft_config={'linear.weight': 1},
                initialize_osft=True,
                upcast_dtype=torch.float32,
                output_dtype=torch.float32,
            ).to(device)
            fsdp_actor = worker_module.FullyShardedDataParallel(
                actor,
                device_id=device,
                use_orig_params=True,
            )
            optimizer = torch.optim.Adam(fsdp_actor.parameters(), lr=0.05)

            torch.manual_seed(1234 + rank)
            inputs = torch.randn(4, 3, device=device)
            loss = fsdp_actor(inputs).sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            with worker_module.FullyShardedDataParallel.state_dict_type(
                fsdp_actor,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=False),
                FullOptimStateDictConfig(rank0_only=False),
            ):
                model_state = fsdp_actor.state_dict()
                optimizer_state = (
                    worker_module.FullyShardedDataParallel.optim_state_dict(
                        fsdp_actor,
                        optimizer,
                    )
                )

            original_factors = snapshot_osft_factors(actor)
            original_optim = snapshot_optimizer_state(optimizer)

            restored_actor = osft_model_class(
                config=SimpleNamespace(),
                osft_config={'linear.weight': 1},
                initialize_osft=True,
                upcast_dtype=torch.float32,
                output_dtype=torch.float32,
            ).to(device)
            fsdp_restored = worker_module.FullyShardedDataParallel(
                restored_actor,
                device_id=device,
                use_orig_params=True,
            )
            restored_optimizer = torch.optim.Adam(
                fsdp_restored.parameters(),
                lr=0.05,
            )

            with worker_module.FullyShardedDataParallel.state_dict_type(
                fsdp_restored,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=False),
                FullOptimStateDictConfig(rank0_only=False),
            ):
                fsdp_restored.load_state_dict(model_state)
                optimizer_state_to_load = (
                    worker_module.FullyShardedDataParallel.optim_state_dict_to_load(
                        fsdp_restored,
                        restored_optimizer,
                        optimizer_state,
                    )
                )
                restored_optimizer.load_state_dict(
                    optimizer_state_to_load
                )

            restored_factors = snapshot_osft_factors(restored_actor)
            restored_optim = snapshot_optimizer_state(restored_optimizer)

            loss = fsdp_restored(inputs).sum()
            loss.backward()
            restored_optimizer.step()
            restored_optimizer.zero_grad(set_to_none=True)

            queue.put(
                {
                    'rank': rank,
                    'factors_match': all(
                        torch.allclose(
                            original_factors[key],
                            restored_factors[key],
                            atol=1e-6,
                        )
                        for key in original_factors
                    ),
                    'optimizer_states_match': len(original_optim)
                    == len(restored_optim)
                    and all(
                        original.keys() == restored.keys()
                        and all(
                            (
                                torch.equal(original[name], restored[name])
                                if torch.is_tensor(original[name])
                                else original[name] == restored[name]
                            )
                            for name in original
                        )
                        for original, restored in zip(
                            original_optim,
                            restored_optim,
                            strict=False,
                        )
                    ),
                }
            )
        finally:
            dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        queue.put({'rank': rank, 'error': repr(exc)})


def run_distributed_osft_reference_resume_cycle(
    rank: int,
    world_size: int,
    init_method: str,
    queue,
) -> None:
    try:
        worker_module = load_osft_worker_module()
        device = torch.device(f'cuda:{rank}')
        torch.cuda.set_device(device)
        osft_utils = worker_module.mini_trainer_osft_utils
        osft_model_class = build_osft_toy_model_class(osft_utils)

        dist.init_process_group(
            'nccl',
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )
        try:
            source_actor = osft_model_class(
                config=SimpleNamespace(),
                osft_config={'linear.weight': 1},
                initialize_osft=True,
                upcast_dtype=torch.float32,
                output_dtype=torch.float32,
            ).to(device)
            fsdp_source = worker_module.FullyShardedDataParallel(
                source_actor,
                device_id=device,
                use_orig_params=True,
            )
            source_optimizer = torch.optim.Adam(
                fsdp_source.parameters(),
                lr=0.05,
            )

            torch.manual_seed(4321 + rank)
            inputs = torch.randn(4, 3, device=device)
            loss = fsdp_source(inputs).sum()
            loss.backward()
            source_optimizer.step()
            source_optimizer.zero_grad(set_to_none=True)

            with worker_module.FullyShardedDataParallel.state_dict_type(
                fsdp_source,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=False),
                FullOptimStateDictConfig(rank0_only=False),
            ):
                model_state = fsdp_source.state_dict()
                optimizer_state = (
                    worker_module.FullyShardedDataParallel.optim_state_dict(
                        fsdp_source,
                        source_optimizer,
                    )
                )

            source_factors = snapshot_osft_factors(source_actor)
            source_optim = snapshot_optimizer_state(source_optimizer)

            base_model = OSFTAuditToyBaseModel(SimpleNamespace())
            base_state = dict(base_model.state_dict()) if rank == 0 else None
            param_keys = list(base_model.state_dict().keys())
            buffer_dict = dict(base_model.named_buffers())

            with torch.device('meta'):
                resume_actor = osft_model_class(
                    config=SimpleNamespace(),
                    osft_config={'linear.weight': 1},
                    initialize_osft=False,
                    upcast_dtype=torch.float32,
                    output_dtype=torch.float32,
                    fsdp2_lazy_init=True,
                    lazy_init_og_state_dict=base_state,
                    lazy_init_param_keys=param_keys,
                    lazy_init_buffer_dict=buffer_dict,
                )

            resume_actor = prepare_lazy_osft_resume_actor(resume_actor)
            resume_actor = (
                worker_module.materialize_lazy_osft_actor_for_resume(
                    resume_actor
                )
            )
            placeholder_zero = has_zero_osft_placeholder(resume_actor)
            resume_actor = resume_actor.to(device)
            fsdp_resume = worker_module.FullyShardedDataParallel(
                resume_actor,
                device_id=device,
                use_orig_params=True,
            )
            resume_optimizer = torch.optim.Adam(
                fsdp_resume.parameters(),
                lr=0.05,
            )

            with worker_module.FullyShardedDataParallel.state_dict_type(
                fsdp_resume,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=False),
                FullOptimStateDictConfig(rank0_only=False),
            ):
                fsdp_resume.load_state_dict(model_state)
                optimizer_state_to_load = (
                    worker_module.FullyShardedDataParallel.optim_state_dict_to_load(
                        fsdp_resume,
                        resume_optimizer,
                        optimizer_state,
                    )
                )
                resume_optimizer.load_state_dict(optimizer_state_to_load)

            restored_factors = snapshot_osft_factors(resume_actor)
            restored_optim = snapshot_optimizer_state(resume_optimizer)

            loss = fsdp_resume(inputs).sum()
            loss.backward()
            resume_optimizer.step()
            resume_optimizer.zero_grad(set_to_none=True)

            queue.put(
                {
                    'rank': rank,
                    'placeholder_zero': placeholder_zero,
                    'resume_initialized': resume_actor.is_initialized,
                    'factors_match': all(
                        torch.allclose(
                            source_factors[key],
                            restored_factors[key],
                            atol=1e-6,
                        )
                        for key in source_factors
                    ),
                    'optimizer_states_match': len(source_optim)
                    == len(restored_optim)
                    and all(
                        source.keys() == restored.keys()
                        and all(
                            (
                                torch.equal(
                                    source[name],
                                    restored[name],
                                )
                                if torch.is_tensor(source[name])
                                else source[name] == restored[name]
                            )
                            for name in source
                        )
                        for source, restored in zip(
                            source_optim,
                            restored_optim,
                            strict=False,
                        )
                    ),
                }
            )
        finally:
            dist.destroy_process_group()
    except Exception as exc:  # pragma: no cover
        queue.put({'rank': rank, 'error': repr(exc)})


def load_splitlora_runtime_modules():
    try:
        peft = importlib.import_module('peft')
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise unittest.SkipTest('peft is not installed') from exc
    importlib.import_module('verl')
    splitlora_model = importlib.import_module(
        'continual_reasoning_gym.core.adapters.splitlora.model'
    )
    splitlora_patch = importlib.import_module(
        'continual_reasoning_gym.core.adapters.splitlora.peft_patch'
    )
    return peft, splitlora_model, splitlora_patch


def load_splitlora_worker_module():
    try:
        return importlib.import_module(
            'continual_reasoning_gym.core.adapters.splitlora.worker'
        )
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(
            'SplitLoRA worker audit requires torch-backed verl runtime: '
            f'{exc}'
        ) from exc


def load_fire_worker_module():
    try:
        return importlib.import_module(
            'continual_reasoning_gym.core.adapters.fire.worker'
        )
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(
            'FIRE worker audit requires torch-backed verl runtime: '
            f'{exc}'
        ) from exc


def load_redo_worker_module():
    try:
        return importlib.import_module(
            'continual_reasoning_gym.core.adapters.redo.worker'
        )
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(
            'ReDo worker audit requires torch-backed verl runtime: '
            f'{exc}'
        ) from exc


def load_ewc_worker_module():
    try:
        return importlib.import_module(
            'continual_reasoning_gym.core.adapters.ewc.worker'
        )
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(
            'EWC worker audit requires torch-backed verl runtime: '
            f'{exc}'
        ) from exc


def reference_splitlora_basis(
    activation_matrix: torch.Tensor,
    *,
    alpha: float,
    task_index: int,
) -> tuple[torch.Tensor, int, float]:
    matrix = activation_matrix.float()
    left_vectors, singular_values, _ = torch.linalg.svd(
        matrix,
        full_matrices=False,
    )
    sval_ratio = singular_values / singular_values.sum()
    indices = torch.arange(1, matrix.shape[0] + 1, device=matrix.device) - 1
    rank_penalty = (matrix.shape[0] - indices.float()) / matrix.shape[0]
    objective = (
        (task_index + 1) * (1 - torch.cumsum(sval_ratio, dim=-1))
        - alpha * rank_penalty
    )
    split_index = int(torch.argmin(objective).item())
    start_index = min(max(split_index, 1) + 1, matrix.shape[0])
    basis = left_vectors[:, start_index:]
    retained_energy = 0.0
    if start_index < matrix.shape[0]:
        retained_energy = float(sval_ratio[start_index:].sum().item())
    return basis, split_index, retained_energy


def as_projection(basis: torch.Tensor) -> torch.Tensor:
    if basis.numel() == 0:
        return torch.zeros(
            basis.shape[0],
            basis.shape[0],
            device=basis.device,
            dtype=basis.dtype,
        )
    return basis @ basis.transpose(0, 1)


def reference_splitlora_feature_update(
    current_matrix: torch.Tensor,
    current_count: int,
    x: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    batch_update = torch.bmm(
        x.detach().permute(0, 2, 1),
        x.detach(),
    ).sum(dim=0)
    total_count = current_count + x.shape[0] * x.shape[1]
    updated = (current_matrix * current_count + batch_update) / total_count
    return updated, total_count


def reference_splitlora_init_weight(
    feature_basis: torch.Tensor,
    current_weight: torch.Tensor,
    *,
    task_index: int,
) -> torch.Tensor:
    random_coeffs = torch.randn(
        feature_basis.shape[1],
        current_weight.shape[0],
        device=current_weight.device,
        dtype=current_weight.dtype,
    )
    initialized_matrix = feature_basis.to(
        device=current_weight.device,
        dtype=current_weight.dtype,
    ) @ random_coeffs
    initialized_matrix = (
        initialized_matrix
        / initialized_matrix.norm()
        * current_weight.norm()
        * (1.0 / (task_index + 1))
    )
    return initialized_matrix.transpose(0, 1)


class FakePromptReplayBatch:
    def __init__(self, scores, rows, *, uids):
        self.batch = {'acc': list(scores)}
        self.non_tensor_batch = {
            'raw_prompt': [row['raw_prompt'] for row in rows],
            'reward_model': [row['reward_model'] for row in rows],
            'data_source': [row['data_source'] for row in rows],
            'extra_info': [row['extra_info'] for row in rows],
            'index': [row['index'] for row in rows],
            'uid': list(uids),
            'tools_kwargs': [row.get('tools_kwargs', {}) for row in rows],
            'interaction_kwargs': [
                row.get('interaction_kwargs', {}) for row in rows
            ],
            'num_turns': [2 for _ in rows],
            'acc': [[float(i), float(i) + 0.5] for i, _ in enumerate(rows)],
            '__num_turns__': [2 for _ in rows],
        }


class FakePromptReplayDataset:
    def __init__(self, length: int = 8):
        self.length = length
        self.current_task = 'task_a'

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict:
        return {
            'raw_prompt': [
                {
                    'role': 'user',
                    'content': f'{self.current_task}:{index}',
                }
            ],
            'data_source': 'reasoning_gym',
            'reward_model': {'ground_truth': str(index)},
            'extra_info': {},
            'index': int(index),
        }


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class OSFTAlgorithmAuditTest(unittest.TestCase):
    def test_optimizer_builder_matches_reference_fsdp_worker_contract(
        self,
    ) -> None:
        worker_module = load_osft_worker_module()

        class FakeOptimizer:
            def __init__(self) -> None:
                self.step_calls = 0

            def step(self, *args, **kwargs):
                del args, kwargs
                self.step_calls += 1
                return 'original-step'

        class FakeActorModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def project_gradients(self) -> None:
                return None

        actor_module = FakeActorModule()
        fake_optimizer = FakeOptimizer()
        fake_worker = SimpleNamespace(rank=0)

        def fake_build_optimizer(parameters, optim_config):
            del optim_config
            self.assertEqual(list(parameters), [actor_module.weight])
            return fake_optimizer

        with unittest.mock.patch.object(
            worker_module,
            'build_optimizer',
            side_effect=fake_build_optimizer,
        ), unittest.mock.patch.object(
            worker_module,
            'get_constant_schedule_with_warmup',
            side_effect=lambda *, optimizer, num_warmup_steps: {
                'kind': 'constant',
                'optimizer': optimizer,
                'num_warmup_steps': num_warmup_steps,
            },
        ):
            optimizer, scheduler = (
                worker_module.OSFTAsyncActorRolloutRefWorker.build_actor_optimizer_components(
                    fake_worker,
                    actor_module,
                    {
                        'total_training_steps': 12,
                        'lr_warmup_steps': 3,
                        'lr_scheduler_type': 'constant',
                    },
                )
            )

        self.assertIs(optimizer, fake_optimizer)
        self.assertIs(scheduler['optimizer'], fake_optimizer)
        self.assertEqual(scheduler['num_warmup_steps'], 3)

    def test_lazy_builder_resume_path_preserves_resume_placeholder_contract(
        self,
    ) -> None:
        worker_module = load_osft_worker_module()

        class ConfigNode(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

        class FakeActorModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.to_calls: list[torch.dtype] = []

            def to(self, dtype):
                self.to_calls.append(dtype)
                return self

        class FakeFSDP(torch.nn.Module):
            def __init__(self, module, **kwargs) -> None:
                super().__init__()
                self.wrapped_module = module
                self.kwargs = kwargs

            def parameters(self, *args, **kwargs):
                return self.wrapped_module.parameters(*args, **kwargs)

        class FakeWorker(worker_module.OSFTAsyncActorRolloutRefWorker):
            def __init__(self, actor_module) -> None:
                self.actor_module = actor_module
                self._is_lora = False
                self.device_mesh = 'fake-mesh'
                self.ulysses_sequence_parallel_size = 1
                self.config = SimpleNamespace(
                    actor=ConfigNode(
                        strategy='fsdp2',
                        fsdp_config=ConfigNode(
                            dtype='bf16',
                            reshard_after_forward=True,
                            mixed_precision=None,
                            wrap_policy=None,
                            forward_prefetch=False,
                            use_orig_params=False,
                        ),
                    ),
                    model=ConfigNode(
                        fused_kernel_options=None,
                    ),
                )

            @property
            def rank(self):
                return 0

            def configure_actor_tokenizer_and_processor(
                self,
                local_path,
                *,
                trust_remote_code,
            ) -> None:
                self.tokenizer_init = (
                    local_path,
                    trust_remote_code,
                )

            def build_actor_model_config(
                self,
                local_path,
                *,
                trust_remote_code,
                override_model_config,
                attn_implementation,
            ):
                self.model_config_call = {
                    'local_path': local_path,
                    'trust_remote_code': trust_remote_code,
                    'override_model_config': dict(override_model_config),
                    'attn_implementation': attn_implementation,
                }
                return SimpleNamespace(name_or_path=local_path)

            def build_actor_module(self, *args, **kwargs):
                del args, kwargs
                return self.actor_module

            def configure_lora_actor_module(self, actor_module):
                return actor_module

        actor_module = FakeActorModule()
        worker = FakeWorker(actor_module)
        fake_optimizer = SimpleNamespace()
        placeholder_calls: list[FakeActorModule] = []
        fsdp_inits: list[FakeFSDP] = []

        def fake_materialize_for_resume(module):
            placeholder_calls.append(module)
            return module

        def fake_build_optimizer(parameters, optim_config):
            self.assertEqual(list(parameters), [actor_module.weight])
            self.assertEqual(optim_config['total_training_steps'], 20)
            return fake_optimizer

        def fake_fsdp_ctor(module, **kwargs):
            fsdp_module = FakeFSDP(module, **kwargs)
            fsdp_inits.append(fsdp_module)
            return fsdp_module

        with unittest.mock.patch.object(
            worker_module,
            'enforce_osft_actor_fsdp_compatibility',
            side_effect=lambda fsdp_config, **kwargs: fsdp_config,
        ), unittest.mock.patch.object(
            worker_module,
            'resolve_fsdp_model_dtype',
            return_value=torch.float32,
        ), unittest.mock.patch.object(
            worker_module,
            'should_skip_osft_svd_for_resume',
            return_value=True,
        ), unittest.mock.patch.object(
            worker_module,
            'materialize_lazy_osft_actor_for_resume',
            side_effect=fake_materialize_for_resume,
        ), unittest.mock.patch.object(
            worker_module,
            'materialize_lazy_osft_actor',
            side_effect=AssertionError('non-resume path should not run'),
        ), unittest.mock.patch.object(
            worker_module.dist,
            'barrier',
            return_value=None,
        ), unittest.mock.patch.object(
            worker_module,
            'print_model_size',
            return_value=None,
        ), unittest.mock.patch.object(
            worker_module,
            'log_gpu_memory_usage',
            return_value=None,
        ), unittest.mock.patch.object(
            worker_module.PrecisionType,
            'to_dtype',
            side_effect=lambda *_args, **_kwargs: torch.float32,
        ), unittest.mock.patch.object(
            worker_module,
            'MixedPrecision',
            side_effect=lambda **kwargs: kwargs,
        ), unittest.mock.patch.object(
            worker_module,
            'get_fsdp_wrap_policy',
            return_value='wrap-policy',
        ), unittest.mock.patch.object(
            worker_module,
            'get_sharding_strategy',
            return_value='sharding-strategy',
        ), unittest.mock.patch.object(
            worker_module,
            'get_device_id',
            return_value='cuda:0',
        ), unittest.mock.patch.object(
            worker_module,
            'FullyShardedDataParallel',
            side_effect=fake_fsdp_ctor,
        ), unittest.mock.patch.object(
            worker_module,
            'build_optimizer',
            side_effect=fake_build_optimizer,
        ), unittest.mock.patch.object(
            worker_module,
            'get_constant_schedule_with_warmup',
            side_effect=lambda *, optimizer, num_warmup_steps: {
                'kind': 'constant',
                'optimizer': optimizer,
                'num_warmup_steps': num_warmup_steps,
            },
        ):
            (
                actor_module_fsdp,
                optimizer,
                scheduler,
                actor_model_config,
            ) = (
                worker_module.OSFTAsyncActorRolloutRefWorker.build_actor_model_optimizer_with_lazy_osft(
                    worker,
                    '/tmp/model',
                    worker.config.actor.fsdp_config,
                    {
                        'total_training_steps': 20,
                        'lr_warmup_steps': 4,
                        'lr_scheduler_type': 'constant',
                    },
                    {
                        'attn_implementation': 'flash_attention_2',
                    },
                )
            )

        self.assertIs(actor_model_config.name_or_path, '/tmp/model')
        self.assertEqual(worker.tokenizer_init, ('/tmp/model', False))
        self.assertEqual(placeholder_calls, [actor_module])
        self.assertEqual(actor_module.to_calls, [torch.float32])
        self.assertEqual(len(fsdp_inits), 1)
        self.assertIs(actor_module_fsdp, fsdp_inits[0])
        self.assertIs(fsdp_inits[0].wrapped_module, actor_module)
        self.assertEqual(
            fsdp_inits[0].kwargs['auto_wrap_policy'],
            'wrap-policy',
        )
        self.assertEqual(
            fsdp_inits[0].kwargs['sharding_strategy'],
            'sharding-strategy',
        )
        self.assertIs(optimizer, fake_optimizer)
        self.assertIs(scheduler['optimizer'], fake_optimizer)
        self.assertEqual(scheduler['num_warmup_steps'], 4)

    def test_svd_split_and_reconstruction_match_manual_truncated_svd(
        self,
    ) -> None:
        create_svd_dict, reconstruct_weight_matrix, _ = (
            load_osft_worker_math_symbols()
        )
        weight = torch.tensor(
            [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]],
            dtype=torch.float32,
        )

        svd_dict = create_svd_dict(weight, top_k=1, output_dtype=torch.float32)
        reconstructed = reconstruct_weight_matrix(
            svd_dict,
            upcast_dtype=torch.float32,
            output_dtype=torch.float32,
        )

        left_vectors, singular_values, right_vectors = torch.linalg.svd(
            weight,
            full_matrices=False,
        )
        expected_high = torch.mm(
            left_vectors[:, :1] * singular_values[:1].unsqueeze(0),
            right_vectors[:1, :],
        )
        expected_low = torch.mm(
            left_vectors[:, 1:] * singular_values[1:].unsqueeze(0),
            right_vectors[1:, :],
        )
        actual_high = torch.mm(
            svd_dict['U_high'] * svd_dict['S_high'].unsqueeze(0),
            svd_dict['V_high'],
        )
        actual_low = torch.mm(
            svd_dict['U_low'] * svd_dict['S_low'].unsqueeze(0),
            svd_dict['V_low'],
        )

        self.assertEqual(svd_dict['rank_high'], 1)
        self.assertTrue(torch.allclose(reconstructed, weight, atol=1e-6))
        self.assertTrue(torch.allclose(actual_high, expected_high, atol=1e-6))
        self.assertTrue(torch.allclose(actual_low, expected_low, atol=1e-6))

    def test_gradient_projection_removes_frozen_subspace_components(
        self,
    ) -> None:
        create_svd_dict, _, project_gradient_to_orthogonal_space = (
            load_osft_worker_math_symbols()
        )
        weight = torch.tensor(
            [[4.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 2.0]],
            dtype=torch.float32,
        )
        svd_dict = create_svd_dict(weight, top_k=1, output_dtype=torch.float32)
        original_u_grad = torch.randn_like(svd_dict['U_low'])
        original_v_grad = torch.randn_like(svd_dict['V_low'])
        svd_dict['U_low'].grad = original_u_grad.clone()
        svd_dict['V_low'].grad = original_v_grad.clone()

        project_gradient_to_orthogonal_space(svd_dict)

        u_overlap = svd_dict['U_high'].transpose(0, 1) @ svd_dict['U_low'].grad
        v_overlap = svd_dict['V_low'].grad @ svd_dict['V_high'].transpose(0, 1)
        self.assertTrue(
            torch.allclose(
                u_overlap,
                torch.zeros_like(u_overlap),
                atol=1e-5,
            )
        )
        self.assertTrue(
            torch.allclose(
                v_overlap,
                torch.zeros_like(v_overlap),
                atol=1e-5,
            )
        )

        svd_dict = create_svd_dict(weight, top_k=1, output_dtype=torch.float32)
        preserved_u_grad = torch.randn_like(svd_dict['U_low'])
        svd_dict['U_low'].grad = preserved_u_grad.clone()
        svd_dict['V_low'].grad = torch.randn_like(svd_dict['V_low'])
        project_gradient_to_orthogonal_space(svd_dict, skip_u=True)
        self.assertTrue(torch.equal(svd_dict['U_low'].grad, preserved_u_grad))

    def test_resume_materialization_populates_expected_placeholder_factors(
        self,
    ) -> None:
        worker_module = load_osft_worker_module()

        class FakeRegistrySpec(SimpleNamespace):
            pass

        class FakeActorModule(torch.nn.Module):
            def __init__(self, weight: torch.Tensor) -> None:
                super().__init__()
                self.requires_fsdp2_initialization = True
                self.initialized = False
                self.upcast_dtype = torch.float32
                self.osft_config = {'weight': 1}
                self.orig_param_registry = {
                    'weight': FakeRegistrySpec(role='osft_target')
                }
                self.osft_paramspec_registry = {
                    'weight': FakeRegistrySpec(
                        U_high='u_high',
                        S_high='s_high',
                        V_high='v_high',
                        U_low='u_low',
                        S_low='s_low',
                        V_low='v_low',
                    )
                }
                self._original_state = {'weight': weight.clone()}
                self.register_buffer('u_high', torch.empty(0, 0))
                self.register_buffer('s_high', torch.empty(0))
                self.register_buffer('v_high', torch.empty(0, 0))
                self.register_parameter(
                    'u_low',
                    torch.nn.Parameter(torch.empty(0, 0)),
                )
                self.register_parameter(
                    's_low',
                    torch.nn.Parameter(torch.empty(0)),
                )
                self.register_parameter(
                    'v_low',
                    torch.nn.Parameter(torch.empty(0, 0)),
                )

            def eject_og_state_dict(self):
                state_dict = self._original_state
                self._original_state = {}
                return state_dict

            def post_fsdp2_wrap_synchronize_state_dict_across_procs(
                self,
                _module,
                state_dict,
            ) -> None:
                self.synced_keys = sorted(state_dict)

            def mark_fsdp2_initialized(self) -> None:
                self.requires_fsdp2_initialization = False
                self.initialized = True

        def fake_set_model_state_dict(*, model, model_state_dict, options):
            del options
            model.u_high = model_state_dict['u_high'].clone()
            model.s_high = model_state_dict['s_high'].clone()
            model.v_high = model_state_dict['v_high'].clone()
            model.u_low = torch.nn.Parameter(model_state_dict['u_low'].clone())
            model.s_low = torch.nn.Parameter(model_state_dict['s_low'].clone())
            model.v_low = torch.nn.Parameter(model_state_dict['v_low'].clone())

        weight = torch.tensor(
            [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]],
            dtype=torch.float32,
        )
        expected_actor = FakeActorModule(weight)
        expected = worker_module.build_placeholder_osft_state_dict(
            expected_actor,
            {'weight': weight.clone()},
        )
        actor = FakeActorModule(weight)

        with unittest.mock.patch.object(
            worker_module.dist,
            'get_rank',
            return_value=0,
        ), unittest.mock.patch.object(
            worker_module.dist,
            'barrier',
            return_value=None,
        ), unittest.mock.patch.object(
            worker_module,
            'set_model_state_dict',
            side_effect=fake_set_model_state_dict,
        ):
            materialized = (
                worker_module.materialize_lazy_osft_actor_for_resume(
                    actor
                )
            )

        self.assertIs(materialized, actor)
        self.assertTrue(actor.initialized)
        self.assertEqual(actor.synced_keys, ['weight'])
        self.assertTrue(torch.allclose(actor.u_high, expected['u_high']))
        self.assertTrue(torch.allclose(actor.s_high, expected['s_high']))
        self.assertTrue(torch.allclose(actor.v_high, expected['v_high']))
        self.assertTrue(torch.allclose(actor.u_low, expected['u_low']))
        self.assertTrue(torch.allclose(actor.s_low, expected['s_low']))
        self.assertTrue(torch.allclose(actor.v_low, expected['v_low']))

    def test_resume_checkpoint_factor_load_round_trip_rebuilds_dense_weight(
        self,
    ) -> None:
        worker_module = load_osft_worker_module()

        class FakeRegistrySpec(SimpleNamespace):
            pass

        class FakeActorModule(torch.nn.Module):
            def __init__(self, weight: torch.Tensor) -> None:
                super().__init__()
                self.requires_fsdp2_initialization = True
                self.initialized = False
                self.upcast_dtype = torch.float32
                self.dtype = weight.dtype
                self.osft_config = {'weight': 1}
                self.orig_param_registry = {
                    'weight': FakeRegistrySpec(role='osft_target')
                }
                self.osft_paramspec_registry = {
                    'weight': FakeRegistrySpec(
                        U_high='weight.osft_u_high',
                        S_high='weight.osft_s_high',
                        V_high='weight.osft_v_high',
                        U_low='weight.osft_u_low',
                        S_low='weight.osft_s_low',
                        V_low='weight.osft_v_low',
                    )
                }
                self._original_state = {'weight': weight.clone()}
                self.register_buffer('u_high', torch.empty(0, 0))
                self.register_buffer('s_high', torch.empty(0))
                self.register_buffer('v_high', torch.empty(0, 0))
                self.register_parameter(
                    'u_low',
                    torch.nn.Parameter(torch.empty(0, 0)),
                )
                self.register_parameter(
                    's_low',
                    torch.nn.Parameter(torch.empty(0)),
                )
                self.register_parameter(
                    'v_low',
                    torch.nn.Parameter(torch.empty(0, 0)),
                )

            def eject_og_state_dict(self):
                state_dict = self._original_state
                self._original_state = {}
                return state_dict

            def post_fsdp2_wrap_synchronize_state_dict_across_procs(
                self,
                _module,
                state_dict,
            ) -> None:
                self.synced_keys = sorted(state_dict)

            def mark_fsdp2_initialized(self) -> None:
                self.requires_fsdp2_initialization = False
                self.initialized = True

            def prepare_state_dict_for_save(
                self,
                state_dict: dict[str, torch.Tensor],
            ) -> dict[str, torch.Tensor]:
                spec = self.osft_paramspec_registry['weight']
                factors = {
                    'U_high': state_dict.pop(spec.U_high),
                    'S_high': state_dict.pop(spec.S_high),
                    'V_high': state_dict.pop(spec.V_high),
                    'U_low': state_dict.pop(spec.U_low),
                    'S_low': state_dict.pop(spec.S_low),
                    'V_low': state_dict.pop(spec.V_low),
                }
                dense = (
                    worker_module.mini_trainer_osft_utils.reconstruct_weight_matrix(
                        factors,
                        upcast_dtype=self.upcast_dtype,
                        output_dtype=self.dtype,
                    )
                )
                state_dict['weight'] = dense
                return state_dict

        class FakeFSDPWrapper(torch.nn.Module):
            def __init__(self, actor: FakeActorModule) -> None:
                super().__init__()
                self._fsdp_wrapped_module = actor

            def state_dict(self):
                spec = self._fsdp_wrapped_module.osft_paramspec_registry[
                    'weight'
                ]
                return {
                    spec.U_high: self._fsdp_wrapped_module.u_high.clone(),
                    spec.S_high: self._fsdp_wrapped_module.s_high.clone(),
                    spec.V_high: self._fsdp_wrapped_module.v_high.clone(),
                    spec.U_low: (
                        self._fsdp_wrapped_module.u_low.detach().clone()
                    ),
                    spec.S_low: (
                        self._fsdp_wrapped_module.s_low.detach().clone()
                    ),
                    spec.V_low: (
                        self._fsdp_wrapped_module.v_low.detach().clone()
                    ),
                }

        def fake_set_model_state_dict(*, model, model_state_dict, options):
            del options
            spec = model.osft_paramspec_registry['weight']
            model.u_high = model_state_dict[spec.U_high].clone()
            model.s_high = model_state_dict[spec.S_high].clone()
            model.v_high = model_state_dict[spec.V_high].clone()
            model.u_low = torch.nn.Parameter(
                model_state_dict[spec.U_low].clone()
            )
            model.s_low = torch.nn.Parameter(
                model_state_dict[spec.S_low].clone()
            )
            model.v_low = torch.nn.Parameter(
                model_state_dict[spec.V_low].clone()
            )

        weight = torch.tensor(
            [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]],
            dtype=torch.float32,
        )
        actor = FakeActorModule(weight)

        with unittest.mock.patch.object(
            worker_module.dist,
            'get_rank',
            return_value=0,
        ), unittest.mock.patch.object(
            worker_module.dist,
            'barrier',
            return_value=None,
        ), unittest.mock.patch.object(
            worker_module,
            'set_model_state_dict',
            side_effect=fake_set_model_state_dict,
        ):
            worker_module.materialize_lazy_osft_actor_for_resume(actor)

        self.assertTrue(
            torch.equal(actor.u_high, torch.zeros_like(actor.u_high))
        )
        self.assertTrue(
            torch.equal(actor.s_high, torch.zeros_like(actor.s_high))
        )
        self.assertTrue(
            torch.equal(actor.v_high, torch.zeros_like(actor.v_high))
        )

        checkpoint_factors = worker_module.create_svd_dict(
            weight,
            top_k=1,
            decompose_existing=True,
            upcast_dtype=torch.float32,
            output_dtype=torch.float32,
        )
        actor.u_high = checkpoint_factors['U_high'].clone()
        actor.s_high = checkpoint_factors['S_high'].clone()
        actor.v_high = checkpoint_factors['V_high'].clone()
        actor.u_low = torch.nn.Parameter(
            checkpoint_factors['U_low'].detach().clone()
        )
        actor.s_low = torch.nn.Parameter(
            checkpoint_factors['S_low'].detach().clone()
        )
        actor.v_low = torch.nn.Parameter(
            checkpoint_factors['V_low'].detach().clone()
        )

        merged_state, unwrap_model = (
            worker_module.prepare_osft_state_dict_for_rollout_sync(
                FakeFSDPWrapper(actor)
            )
        )

        self.assertIs(unwrap_model, actor)
        self.assertEqual(sorted(merged_state), ['weight'])
        self.assertTrue(
            torch.allclose(merged_state['weight'], weight, atol=1e-6)
        )

    def test_distributed_resume_materialization_matches_rank0_placeholder(
        self,
    ) -> None:
        if not torch.distributed.is_available():
            self.skipTest('torch.distributed not available')

        world_size = DIST_WORLD_SIZE
        if torch.cuda.is_available():
            start_method = 'spawn'
        else:
            start_method = (
                'fork'
                if 'fork' in torch.multiprocessing.get_all_start_methods()
                else 'spawn'
            )
        ctx = torch.multiprocessing.get_context(start_method)
        queue = ctx.Queue()
        with tempfile.TemporaryDirectory() as tmpdir:
            init_method = f'file://{tmpdir}/dist-init'
            processes = [
                ctx.Process(
                    target=run_distributed_osft_resume_worker,
                    args=(rank, world_size, init_method, queue),
                )
                for rank in range(world_size)
            ]
            for process in processes:
                process.start()
            results = [queue.get(timeout=30) for _ in range(world_size)]
            for process in processes:
                process.join(timeout=30)

        for process in processes:
            self.assertEqual(
                process.exitcode,
                0,
                msg=f'distributed worker exited with {process.exitcode}',
            )

        by_rank = {result['rank']: result for result in results}
        self.assertEqual(set(by_rank), {0, 1})
        for result in results:
            self.assertNotIn('error', result, msg=str(result))
            self.assertTrue(result['initialized'])
            self.assertEqual(result['u_high'], result['expected_u_high'])
            self.assertEqual(result['s_high'], result['expected_s_high'])
            self.assertEqual(result['v_high'], result['expected_v_high'])
            self.assertEqual(result['u_low'], result['expected_u_low'])
            self.assertEqual(result['s_low'], result['expected_s_low'])
            self.assertEqual(result['v_low'], result['expected_v_low'])

        self.assertEqual(by_rank[0]['u_low'], by_rank[1]['u_low'])
        self.assertEqual(by_rank[0]['v_low'], by_rank[1]['v_low'])
        self.assertEqual(by_rank[0]['u_high'], by_rank[1]['u_high'])

    def test_reference_fsdp_sharded_round_trip_preserves_optimizer_state(
        self,
    ) -> None:
        if not torch.cuda.is_available():
            self.skipTest('CUDA not available')
        if torch.cuda.device_count() < DIST_WORLD_SIZE:
            self.skipTest('need at least 2 CUDA devices')

        world_size = DIST_WORLD_SIZE
        ctx = torch.multiprocessing.get_context('spawn')
        queue = ctx.Queue()
        with tempfile.TemporaryDirectory() as tmpdir:
            init_method = f'file://{tmpdir}/dist-init'
            processes = [
                ctx.Process(
                    target=run_distributed_osft_realmodel_sharded_roundtrip,
                    args=(rank, world_size, init_method, queue),
                )
                for rank in range(world_size)
            ]
            for process in processes:
                process.start()
            results = [queue.get(timeout=60) for _ in range(world_size)]
            for process in processes:
                process.join(timeout=60)

        for process in processes:
            self.assertEqual(
                process.exitcode,
                0,
                msg=f'distributed worker exited with {process.exitcode}',
            )

        by_rank = {result['rank']: result for result in results}
        self.assertEqual(set(by_rank), {0, 1})
        for result in results:
            self.assertNotIn('error', result, msg=str(result))
            self.assertTrue(result['factors_match'])
            self.assertTrue(result['optimizer_states_match'])

    def test_reference_fsdp_resume_cycle_composes_placeholder_restore(
        self,
    ) -> None:
        if not torch.cuda.is_available():
            self.skipTest('CUDA not available')
        if torch.cuda.device_count() < DIST_WORLD_SIZE:
            self.skipTest('need at least 2 CUDA devices')

        world_size = DIST_WORLD_SIZE
        ctx = torch.multiprocessing.get_context('spawn')
        queue = ctx.Queue()
        with tempfile.TemporaryDirectory() as tmpdir:
            init_method = f'file://{tmpdir}/dist-init'
            processes = [
                ctx.Process(
                    target=run_distributed_osft_reference_resume_cycle,
                    args=(rank, world_size, init_method, queue),
                )
                for rank in range(world_size)
            ]
            for process in processes:
                process.start()
            results = [queue.get(timeout=90) for _ in range(world_size)]
            for process in processes:
                process.join(timeout=90)

        for process in processes:
            self.assertEqual(
                process.exitcode,
                0,
                msg=f'distributed worker exited with {process.exitcode}',
            )

        by_rank = {result['rank']: result for result in results}
        self.assertEqual(set(by_rank), {0, 1})
        for result in results:
            self.assertNotIn('error', result, msg=str(result))
            self.assertTrue(result['placeholder_zero'])
            self.assertTrue(result['resume_initialized'])
            self.assertTrue(result['factors_match'])
            self.assertTrue(result['optimizer_states_match'])


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class SplitLoRABasisAuditTest(unittest.TestCase):
    @staticmethod
    def build_splitlora_test_model(peft, *, target_modules):
        class ToyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = torch.nn.Linear(4, 4, bias=False)
                self.v_proj = torch.nn.Linear(4, 4, bias=False)

            def forward(self, input_ids=None, **kwargs):
                x = input_ids if input_ids is not None else kwargs['x']
                return self.q_proj(x) + self.v_proj(x)

        return peft.get_peft_model(
            ToyModel(),
            peft.LoraConfig(
                task_type=peft.TaskType.FEATURE_EXTRACTION,
                r=1,
                lora_alpha=1,
                target_modules=list(target_modules),
            ),
        )

    @staticmethod
    def run_splitlora_training_steps(model, optimizer, inputs, *, steps: int):
        for _ in range(steps):
            loss = model(input_ids=inputs).pow(2).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    @staticmethod
    def activate_splitlora_task(worker_cls, worker, task_name: str):
        return worker_cls.activate_splitlora_task(worker, task_name)

    @staticmethod
    def build_splitlora_worker(worker_cls, model, *, enable_settings):
        class FakeSplitLoRAWorker(worker_cls):
            @property
            def rank(self):
                return 0

            def splitlora_actor_model(self):
                return self._test_actor_model

            def splitlora_param_context(self):
                return contextlib.nullcontext()

        worker = object.__new__(FakeSplitLoRAWorker)
        worker.config = SimpleNamespace(model=enable_settings)
        worker._test_actor_model = model
        return worker

    def build_splitlora_checkpoint_patches(
        self,
        splitlora_worker,
        *,
        source_model,
        restored_model,
    ):
        def fake_super_save_checkpoint(
            worker_self,
            local_path,
            hdfs_path=None,
            global_step=0,
            max_ckpt_to_keep=None,
        ):
            del worker_self, hdfs_path, global_step, max_ckpt_to_keep
            torch.save(
                source_model.state_dict(),
                f'{local_path}/model_state.pt',
            )

        def fake_super_load_checkpoint(
            worker_self,
            local_path,
            hdfs_path=None,
            *,
            del_local_after_load=False,
        ):
            del worker_self, hdfs_path, del_local_after_load
            restored_q = restored_model.base_model.model.q_proj
            source_q = source_model.base_model.model.q_proj
            self.assertEqual(
                tuple(restored_q.splitlora_feature_basis.shape),
                tuple(source_q.splitlora_feature_basis.shape),
            )
            load_result = restored_model.load_state_dict(
                torch.load(
                    f'{local_path}/model_state.pt',
                    map_location='cpu',
                )
            )
            self.assertFalse(load_result.missing_keys)
            self.assertFalse(load_result.unexpected_keys)

        save_patch = unittest.mock.patch.object(
            splitlora_worker.AsyncActorRolloutRefWorker,
            'save_checkpoint',
            new=fake_super_save_checkpoint,
        )
        load_patch = unittest.mock.patch.object(
            splitlora_worker.AsyncActorRolloutRefWorker,
            'load_checkpoint',
            new=fake_super_load_checkpoint,
        )
        return save_patch, load_patch

    def test_basis_matches_official_split_rule_without_cap(self) -> None:
        activation = torch.diag(torch.tensor([9.0, 4.0, 2.0, 1.0]))
        expected_basis, expected_split, expected_energy = (
            reference_splitlora_basis(
                activation,
                alpha=5.0,
                task_index=0,
            )
        )
        actual_basis, summary = compute_splitlora_basis(
            activation,
            alpha=5.0,
            task_index=0,
            max_basis_size=16,
            basis_cap_policy='tail',
        )

        self.assertEqual(summary['split_index'], expected_split)
        self.assertAlmostEqual(summary['retained_energy'], expected_energy)
        self.assertEqual(summary['basis_dim'], expected_basis.shape[1])
        self.assertTrue(
            torch.allclose(
                as_projection(actual_basis),
                as_projection(expected_basis),
                atol=1e-6,
            )
        )

    def test_basis_cap_policy_preserves_official_subspace_order(self) -> None:
        activation = torch.diag(torch.tensor([9.0, 4.0, 2.0, 1.0]))
        uncapped_basis, _, _ = reference_splitlora_basis(
            activation,
            alpha=5.0,
            task_index=0,
        )
        head_basis, head_summary = compute_splitlora_basis(
            activation,
            alpha=5.0,
            task_index=0,
            max_basis_size=1,
            basis_cap_policy='head',
        )
        tail_basis, tail_summary = compute_splitlora_basis(
            activation,
            alpha=5.0,
            task_index=0,
            max_basis_size=1,
            basis_cap_policy='tail',
        )

        self.assertEqual(head_summary['basis_dim'], 1)
        self.assertEqual(tail_summary['basis_dim'], 1)
        self.assertTrue(
            torch.allclose(
                as_projection(head_basis),
                as_projection(uncapped_basis[:, :1]),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                as_projection(tail_basis),
                as_projection(uncapped_basis[:, -1:]),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                head_basis.transpose(0, 1) @ head_basis,
                torch.eye(1),
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                tail_basis.transpose(0, 1) @ tail_basis,
                torch.eye(1),
                atol=1e-6,
            )
        )

    def test_feature_basis_initialization_matches_official_rule(self) -> None:
        if not hasattr(SplitLoRALinear, '_initialize_from_feature_basis'):
            raise unittest.SkipTest('real SplitLoRALinear is unavailable')

        class FakeAdapter(SimpleNamespace):
            pass

        class FakeLayer(SimpleNamespace):
            pass

        feature_basis = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
            dtype=torch.float32,
        )
        initial_weight = torch.tensor(
            [[0.2, -0.3, 0.4, -0.1], [0.5, 0.6, -0.2, 0.1]],
            dtype=torch.float32,
        )
        fake_layer = FakeLayer(
            splitlora_feature_basis=feature_basis.clone(),
            lora_A={
                'default': FakeAdapter(
                    weight=torch.nn.Parameter(initial_weight.clone())
                )
            },
        )

        torch.manual_seed(7)
        expected = reference_splitlora_init_weight(
            feature_basis,
            initial_weight,
            task_index=2,
        )
        torch.manual_seed(7)
        SplitLoRALinear._initialize_from_feature_basis(
            fake_layer,
            task_index=2,
            adapter_name='default',
        )

        self.assertTrue(
            torch.allclose(
                fake_layer.lora_A['default'].weight,
                expected,
                atol=1e-6,
            )
        )

    def test_feature_accumulation_matches_official_running_average(
        self,
    ) -> None:
        if not hasattr(SplitLoRALinear, '_maybe_collect_features'):
            raise unittest.SkipTest('real SplitLoRALinear is unavailable')

        class FakeLayer(SimpleNamespace):
            pass

        inputs = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0]], [[0.0, 1.0], [1.0, 0.0]]],
            dtype=torch.float32,
        )
        fake_layer = FakeLayer(
            splitlora_collect_stats=torch.ones((), dtype=torch.bool),
            in_features=2,
            splitlora_cur_matrix=torch.zeros(2, 2, dtype=torch.float32),
            splitlora_num_feature_samples=torch.zeros((), dtype=torch.long),
            splitlora_seen_tokens=torch.zeros((), dtype=torch.long),
        )

        expected_matrix, expected_count = reference_splitlora_feature_update(
            fake_layer.splitlora_cur_matrix.clone(),
            0,
            inputs,
        )
        SplitLoRALinear._maybe_collect_features(fake_layer, inputs)

        self.assertTrue(
            torch.allclose(fake_layer.splitlora_cur_matrix, expected_matrix)
        )
        self.assertEqual(
            int(fake_layer.splitlora_num_feature_samples.item()),
            expected_count,
        )
        self.assertEqual(
            int(fake_layer.splitlora_seen_tokens.item()),
            expected_count,
        )

    def test_layer_cycle_matches_reference_merge_basis_and_next_task_init(
        self,
    ) -> None:
        if not hasattr(SplitLoRALinear, 'prepare_for_task'):
            raise unittest.SkipTest('real SplitLoRALinear is unavailable')

        class FakeAdapter(torch.nn.Module):
            def __init__(self, weight: torch.Tensor) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(weight.clone())

        class FakeLayer:
            _reset_feature_stats = SplitLoRALinear._reset_feature_stats
            _subspace_updates_enabled = (
                SplitLoRALinear._subspace_updates_enabled
            )
            _initialize_from_feature_basis = (
                SplitLoRALinear._initialize_from_feature_basis
            )
            _configure_projection_trainability = (
                SplitLoRALinear._configure_projection_trainability
            )
            _merge_adapter_into_base = SplitLoRALinear._merge_adapter_into_base

            def __init__(self) -> None:
                self.in_features = 4
                self._splitlora_config = SimpleNamespace(
                    split_alpha=5.0,
                    enable_subspace_updates=True,
                )
                self._splitlora_max_basis_size = 16
                self._splitlora_basis_cap_policy = 'tail'
                self.lora_A = {
                    'default': FakeAdapter(
                        torch.tensor(
                            [[0.3, -0.4, 0.2, 0.1], [0.2, 0.1, -0.5, 0.6]],
                            dtype=torch.float32,
                        )
                    )
                }
                self.lora_B = {
                    'default': FakeAdapter(
                        torch.tensor(
                            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                            dtype=torch.float32,
                        )
                    )
                }
                self.lora_bias = {'default': False}
                self.scaling = {'default': 1.0}
                self.base_layer = torch.nn.Linear(4, 3, bias=False)
                with torch.no_grad():
                    self.base_layer.weight.zero_()
                self.splitlora_feature_basis = torch.empty(4, 0)
                self.splitlora_feature_samples = torch.zeros(
                    4,
                    4,
                    dtype=torch.float16,
                )
                self.splitlora_num_feature_samples = torch.zeros(
                    (),
                    dtype=torch.long,
                )
                self.splitlora_seen_tokens = torch.zeros(
                    (),
                    dtype=torch.long,
                )
                self.splitlora_collect_stats = torch.zeros(
                    (),
                    dtype=torch.bool,
                )
                self.splitlora_cur_matrix = torch.zeros(
                    4,
                    4,
                    dtype=torch.float32,
                )
                self.splitlora_last_task_index = torch.full(
                    (),
                    -1,
                    dtype=torch.long,
                )
                self.active_adapters = ['default']

            def set_adapter(
                self,
                adapter_name: str,
                *,
                inference_mode: bool = False,
            ) -> None:
                del inference_mode
                self.active_adapters = [adapter_name]

            def get_base_layer(self):
                return self.base_layer

            def get_delta_weight(self, adapter_name: str) -> torch.Tensor:
                lora_a = self.lora_A[adapter_name].weight
                lora_b = self.lora_B[adapter_name].weight
                return (lora_b @ lora_a) * self.scaling[adapter_name]

        fake_layer = FakeLayer()

        SplitLoRALinear.prepare_for_task(
            fake_layer,
            task_index=0,
            adapter_name='default',
            reset_adapter=True,
        )
        self.assertFalse(fake_layer.lora_A['default'].weight.requires_grad)
        self.assertTrue(fake_layer.lora_B['default'].weight.requires_grad)

        inputs = torch.tensor(
            [
                [[1.0, 2.0, 0.0, 1.0], [3.0, 1.0, 1.0, 0.0]],
                [[0.0, 1.0, 2.0, 1.0], [1.0, 0.0, 1.0, 3.0]],
            ],
            dtype=torch.float32,
        )
        expected_matrix, expected_count = reference_splitlora_feature_update(
            fake_layer.splitlora_cur_matrix.clone(),
            0,
            inputs,
        )
        SplitLoRALinear._maybe_collect_features(fake_layer, inputs)
        self.assertTrue(
            torch.allclose(fake_layer.splitlora_cur_matrix, expected_matrix)
        )
        self.assertEqual(
            int(fake_layer.splitlora_num_feature_samples.item()),
            expected_count,
        )

        trained_a = torch.tensor(
            [[0.2, -0.3, 0.4, -0.1], [0.5, 0.6, -0.2, 0.1]],
            dtype=torch.float32,
        )
        trained_b = torch.tensor(
            [[0.3, -0.4], [0.2, 0.1], [-0.5, 0.6]],
            dtype=torch.float32,
        )
        with torch.no_grad():
            fake_layer.lora_A['default'].weight.copy_(trained_a)
            fake_layer.lora_B['default'].weight.copy_(trained_b)

        expected_delta = trained_b @ trained_a
        expected_basis, expected_split, expected_energy = (
            reference_splitlora_basis(
                expected_matrix,
                alpha=5.0,
                task_index=0,
            )
        )

        summary = SplitLoRALinear.finalize_for_task(
            fake_layer,
            task_index=0,
            adapter_name='default',
        )

        self.assertTrue(
            torch.allclose(
                fake_layer.base_layer.weight,
                expected_delta,
                atol=1e-6,
            )
        )
        self.assertEqual(summary['num_samples'], expected_count)
        self.assertEqual(summary['split_index'], expected_split)
        self.assertAlmostEqual(summary['retained_energy'], expected_energy)
        self.assertTrue(
            torch.allclose(
                as_projection(fake_layer.splitlora_feature_basis),
                as_projection(expected_basis),
                atol=1e-6,
            )
        )
        self.assertEqual(int(fake_layer.splitlora_collect_stats.item()), 0)
        self.assertEqual(
            int(fake_layer.splitlora_num_feature_samples.item()),
            0,
        )
        self.assertEqual(int(fake_layer.splitlora_seen_tokens.item()), 0)

        current_weight = fake_layer.lora_A['default'].weight.detach().clone()
        torch.manual_seed(13)
        expected_init = reference_splitlora_init_weight(
            fake_layer.splitlora_feature_basis,
            current_weight,
            task_index=1,
        )
        torch.manual_seed(13)
        SplitLoRALinear.prepare_for_task(
            fake_layer,
            task_index=1,
            adapter_name='default',
            reset_adapter=True,
        )

        self.assertTrue(
            torch.allclose(
                fake_layer.lora_A['default'].weight,
                expected_init,
                atol=1e-6,
            )
        )
        self.assertTrue(
            torch.equal(
                fake_layer.lora_B['default'].weight,
                torch.zeros_like(fake_layer.lora_B['default'].weight),
            )
        )
        self.assertFalse(fake_layer.lora_A['default'].weight.requires_grad)
        self.assertTrue(fake_layer.lora_B['default'].weight.requires_grad)

    def test_peft_wrapped_training_cycle_matches_splitlora_contract(
        self,
    ) -> None:
        peft, splitlora_model, splitlora_patch = (
            load_splitlora_runtime_modules()
        )

        class ToyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_proj = torch.nn.Linear(4, 4, bias=False)

            def forward(self, input_ids=None, **kwargs):
                x = input_ids if input_ids is not None else kwargs['x']
                return self.q_proj(x)

        splitlora_patch.restore_splitlora()
        splitlora_patch.enable_splitlora(
            {
                'splitlora': {
                    'enabled': True,
                    'rank': 2,
                    'alpha': 4,
                    'target_modules': ['q_proj'],
                    'feature_sample_size': 8,
                    'feature_sample_per_step': 4,
                    'max_basis_size': 4,
                }
            }
        )
        try:
            model = peft.get_peft_model(
                ToyModel(),
                peft.LoraConfig(
                    task_type=peft.TaskType.FEATURE_EXTRACTION,
                    r=1,
                    lora_alpha=1,
                    target_modules=['q_proj'],
                ),
            )
            layer = model.base_model.model.q_proj
            base_before = layer.get_base_layer().weight.detach().clone()

            splitlora_model.transition_task(model, 'task_a')
            self.assertIsInstance(layer, SplitLoRALinear)
            self.assertFalse(layer.lora_A['default'].weight.requires_grad)
            self.assertTrue(layer.lora_B['default'].weight.requires_grad)

            optimizer = torch.optim.SGD(
                [param for param in model.parameters() if param.requires_grad],
                lr=0.1,
            )
            lora_a_before = layer.lora_A['default'].weight.detach().clone()
            lora_b_before = layer.lora_B['default'].weight.detach().clone()

            inputs = torch.tensor(
                [
                    [1.0, 2.0, 0.0, 1.0],
                    [3.0, 1.0, 1.0, 0.0],
                    [0.0, 1.0, 2.0, 1.0],
                    [1.0, 0.0, 1.0, 3.0],
                ],
                dtype=torch.float32,
            )
            loss = model(input_ids=inputs).pow(2).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            self.assertTrue(
                torch.allclose(
                    layer.lora_A['default'].weight,
                    lora_a_before,
                    atol=1e-7,
                )
            )
            self.assertFalse(
                torch.allclose(
                    layer.lora_B['default'].weight,
                    lora_b_before,
                    atol=1e-7,
                )
            )
            self.assertGreater(
                int(layer.splitlora_num_feature_samples.item()),
                0,
            )

            trained_a = layer.lora_A['default'].weight.detach().clone()
            trained_b = layer.lora_B['default'].weight.detach().clone()
            expected_delta = (
                trained_b @ trained_a
            ) * layer.scaling['default']
            expected_basis, expected_split, expected_energy = (
                reference_splitlora_basis(
                    layer.splitlora_cur_matrix.detach().clone(),
                    alpha=4.0,
                    task_index=0,
                )
            )

            torch.manual_seed(17)
            expected_init = reference_splitlora_init_weight(
                expected_basis,
                trained_a,
                task_index=1,
            )
            torch.manual_seed(17)
            transition_payload = splitlora_model.transition_task(
                model,
                'task_b',
            )

            self.assertTrue(
                torch.allclose(
                    layer.get_base_layer().weight,
                    base_before + expected_delta,
                    atol=1e-5,
                )
            )
            self.assertEqual(
                transition_payload['finalized_previous_task'],
                'task_a',
            )
            self.assertEqual(
                transition_payload['finalized_summary']['layer_count'],
                1,
            )
            self.assertEqual(
                transition_payload['finalized_summary']['max_basis_dim'],
                expected_basis.shape[1],
            )
            self.assertEqual(
                transition_payload['finalized_layers'][0]['split_index'],
                expected_split,
            )
            self.assertAlmostEqual(
                transition_payload['finalized_layers'][0]['retained_energy'],
                expected_energy,
            )
            self.assertGreater(
                int(layer.splitlora_feature_basis.shape[1]),
                0,
            )
            self.assertTrue(
                torch.allclose(
                    layer.lora_A['default'].weight,
                    expected_init,
                    atol=1e-5,
                )
            )
            self.assertTrue(
                torch.equal(
                    layer.lora_B['default'].weight,
                    torch.zeros_like(layer.lora_B['default'].weight),
                )
            )

            description = splitlora_model.describe_splitlora_model(model)
            self.assertEqual(description['state']['active_task'], 'task_b')
            self.assertEqual(len(description['subspace_history']), 1)
        finally:
            splitlora_patch.restore_splitlora()

    def test_worker_checkpoint_round_trip_preserves_multimodule_runtime_graph(
        self,
    ) -> None:
        peft, splitlora_model, splitlora_patch = (
            load_splitlora_runtime_modules()
        )
        splitlora_worker = load_splitlora_worker_module()

        splitlora_patch.restore_splitlora()
        enable_settings = {
            'splitlora': {
                'enabled': True,
                'rank': 2,
                'alpha': 4,
                'target_modules': ['q_proj', 'v_proj'],
                'feature_sample_size': 8,
                'feature_sample_per_step': 4,
                'max_basis_size': 4,
            }
        }
        splitlora_patch.enable_splitlora(enable_settings)
        try:
            model = self.build_splitlora_test_model(
                peft,
                target_modules=('q_proj', 'v_proj'),
            )
            save_worker = self.build_splitlora_worker(
                splitlora_worker.SplitLoRAActorRolloutRefWorker,
                model,
                enable_settings=enable_settings,
            )
            task_a_payload = self.activate_splitlora_task(
                splitlora_worker.SplitLoRAActorRolloutRefWorker,
                save_worker,
                'task_a',
            )
            optimizer = torch.optim.SGD(
                [param for param in model.parameters() if param.requires_grad],
                lr=0.1,
            )
            task_a_inputs = torch.tensor(
                [
                    [1.0, 2.0, 0.0, 1.0],
                    [3.0, 1.0, 1.0, 0.0],
                    [0.0, 1.0, 2.0, 1.0],
                    [1.0, 0.0, 1.0, 3.0],
                ],
                dtype=torch.float32,
            )
            self.run_splitlora_training_steps(
                model,
                optimizer,
                task_a_inputs,
                steps=2,
            )

            task_b_payload = self.activate_splitlora_task(
                splitlora_worker.SplitLoRAActorRolloutRefWorker,
                save_worker,
                'task_b',
            )
            task_b_inputs = torch.tensor(
                [
                    [0.5, -1.0, 1.5, 0.0],
                    [-0.5, 0.0, 0.5, 1.0],
                    [1.0, -0.5, 0.0, 0.5],
                    [0.0, 1.0, -1.0, 1.5],
                ],
                dtype=torch.float32,
            )
            self.run_splitlora_training_steps(
                model,
                optimizer,
                task_b_inputs,
                steps=2,
            )

            description_before = splitlora_model.describe_splitlora_model(
                model
            )
            self.assertEqual(
                description_before['state']['active_task'],
                'task_b',
            )
            self.assertEqual(len(description_before['subspace_history']), 2)
            self.assertIsNone(task_a_payload['finalized_previous_task'])
            self.assertEqual(
                task_b_payload['finalized_previous_task'],
                'task_a',
            )
            self.assertEqual(
                task_b_payload['finalized_summary']['layer_count'],
                2,
            )

            restored_model = self.build_splitlora_test_model(
                peft,
                target_modules=('q_proj', 'v_proj'),
            )
            restored_worker = self.build_splitlora_worker(
                splitlora_worker.SplitLoRAActorRolloutRefWorker,
                restored_model,
                enable_settings=enable_settings,
            )
            save_patch, load_patch = self.build_splitlora_checkpoint_patches(
                splitlora_worker,
                source_model=model,
                restored_model=restored_model,
            )
            with (
                tempfile.TemporaryDirectory() as tmpdir,
                save_patch,
                load_patch,
            ):
                splitlora_worker.SplitLoRAActorRolloutRefWorker.save_checkpoint(
                    save_worker,
                    tmpdir,
                )
                splitlora_worker.SplitLoRAActorRolloutRefWorker.load_checkpoint(
                    restored_worker,
                    tmpdir,
                )

                description_after = splitlora_model.describe_splitlora_model(
                    restored_model
                )
                self.assertEqual(
                    description_after['state']['active_task'],
                    'task_b',
                )
                self.assertEqual(
                    description_after['state'],
                    description_before['state'],
                )
                self.assertEqual(
                    description_after['subspace_history'],
                    description_before['subspace_history'],
                )
                for before_layer, after_layer in zip(
                    sorted(
                        description_before['layers'],
                        key=lambda layer: layer['layer_name'],
                    ),
                    sorted(
                        description_after['layers'],
                        key=lambda layer: layer['layer_name'],
                    ),
                    strict=True,
                ):
                    self.assertEqual(
                        before_layer['layer_name'],
                        after_layer['layer_name'],
                    )
                    self.assertEqual(
                        before_layer['basis_dim'],
                        after_layer['basis_dim'],
                    )
                    self.assertEqual(
                        before_layer['num_samples'],
                        after_layer['num_samples'],
                    )

                transition_payload = self.activate_splitlora_task(
                    splitlora_worker.SplitLoRAActorRolloutRefWorker,
                    restored_worker,
                    'task_c',
                )
                self.assertEqual(
                    transition_payload['finalized_previous_task'],
                    'task_b',
                )
                self.assertEqual(
                    transition_payload['finalized_summary']['layer_count'],
                    2,
                )
                self.assertEqual(
                    transition_payload['tracker_size'],
                    4,
                )
        finally:
            splitlora_patch.restore_splitlora()


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class EWCAlgorithmAuditTest(unittest.TestCase):
    def build_ewc_actor(self, model, *, ewc_config: EWCConfig):
        ewc_worker_module = load_ewc_worker_module()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        actor = object.__new__(ewc_worker_module.EWCDataParallelPPOActor)
        actor.config = SimpleNamespace()
        actor.actor_module = model
        actor.actor_optimizer = optimizer
        actor.use_prefix_grouper = False
        actor.scaler = None
        actor.ewc_config = ewc_config
        actor.ewc_state = OnlineEWCState(ewc_config)
        actor.current_task_name = None
        return actor, ewc_worker_module

    def test_consolidation_uses_decay_weighted_fisher_and_mean(self) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 3.0]]))

        state = OnlineEWCState(
            EWCConfig(enabled=True, fisher_decay=0.5, eps=1e-8)
        )
        named_params = state.iter_trainable_named_params(model)
        state.accumulate_fisher_from_grads(
            named_params=named_params,
            grads=(torch.ones_like(model.weight),),
            task_name='task_a',
        )
        state.consolidate_current_task(model, task_name='task_a')
        old_mean = model.weight.detach().float().clone()
        old_fisher = torch.ones_like(old_mean)

        with torch.no_grad():
            model.weight.copy_(torch.tensor([[5.0, 7.0]]))
        new_mean = model.weight.detach().float().clone()
        state.accumulate_fisher_from_grads(
            named_params=named_params,
            grads=(torch.full_like(model.weight, 2.0),),
            task_name='task_b',
        )
        state.consolidate_current_task(model, task_name='task_b')

        expected_fisher = 0.5 * old_fisher + 4.0 * torch.ones_like(new_mean)
        expected_mean = (
            0.5 * old_fisher * old_mean + 4.0 * new_mean
        ) / (expected_fisher + 1e-8)

        self.assertTrue(
            torch.allclose(
                state.reference_fishers['weight'],
                expected_fisher,
            )
        )
        self.assertTrue(
            torch.allclose(
                state.reference_means['weight'],
                expected_mean,
            )
        )

    def test_penalty_matches_manual_weighted_quadratic(self) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        state = OnlineEWCState(EWCConfig(enabled=True, fisher_decay=1.0))
        named_params = state.iter_trainable_named_params(model)
        state.accumulate_fisher_from_grads(
            named_params=named_params,
            grads=(torch.full_like(model.weight, 2.0),),
            task_name='task_a',
        )
        state.consolidate_current_task(model, task_name='task_a')

        with torch.no_grad():
            model.weight.add_(torch.tensor([[1.5, -0.5]]))

        fisher = state.reference_fishers['weight']
        mean = state.reference_means['weight'].to(model.weight.device)
        expected = torch.sum(fisher * (model.weight.float() - mean) ** 2)
        penalty = state.estimate_penalty(model)
        self.assertTrue(torch.allclose(penalty, expected))

    def test_actor_estimate_penalty_tracks_current_task_fisher(self) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        actor, _ = self.build_ewc_actor(
            model,
            ewc_config=EWCConfig(enabled=True, fisher_decay=0.7),
        )
        actor.set_current_task('task_a')

        inputs = torch.tensor([[1.0, -1.0], [0.5, 2.0]])
        policy_loss = actor.actor_module(inputs).pow(2).sum()
        named_params = actor.ewc_state.iter_trainable_named_params(
            actor.actor_module
        )
        expected_grads = torch.autograd.grad(
            policy_loss,
            [param for _, param in named_params],
            retain_graph=True,
            allow_unused=True,
        )
        expected_state = OnlineEWCState(
            EWCConfig(enabled=True, fisher_decay=0.7)
        )
        expected_state.accumulate_fisher_from_grads(
            named_params=expected_state.iter_trainable_named_params(model),
            grads=expected_grads,
            task_name='task_a',
        )

        penalty = actor.estimate_ewc_penalty(policy_loss)

        self.assertEqual(float(penalty), 0.0)
        self.assertEqual(actor.current_task_name, 'task_a')
        self.assertEqual(actor.ewc_state.pending_task_name, 'task_a')
        self.assertTrue(
            torch.allclose(
                actor.ewc_state.pending_fisher_sums['weight'],
                expected_state.pending_fisher_sums['weight'],
            )
        )

    def test_worker_task_switch_consolidates_and_activates_next_task(
        self,
    ) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        actor, ewc_worker_module = self.build_ewc_actor(
            model,
            ewc_config=EWCConfig(enabled=True, penalty_coef=2.0),
        )
        actor.set_current_task('task_a')
        inputs = torch.tensor([[1.0, 2.0]])
        policy_loss = actor.actor_module(inputs).sum()
        penalty_before = actor.estimate_ewc_penalty(policy_loss)

        class FakeWorker(ewc_worker_module.EWCActorRolloutRefWorker):
            @property
            def rank(self):
                return 0

        worker = object.__new__(FakeWorker)
        worker._is_actor = True
        worker.actor = actor

        summary = (
            ewc_worker_module.EWCActorRolloutRefWorker.consolidate_ewc_task(
                worker,
                'task_a',
                'task_b',
            )
        )

        self.assertEqual(penalty_before.detach().item(), 0.0)
        self.assertIsNotNone(summary)
        self.assertTrue(summary['consolidated'])
        self.assertEqual(summary['task_name'], 'task_a')
        self.assertGreater(summary['fisher_samples'], 0)
        self.assertEqual(summary['num_params'], 1)
        self.assertEqual(actor.current_task_name, 'task_b')
        self.assertTrue(actor.ewc_state.has_reference())

        with torch.no_grad():
            model.weight.add_(1.0)
        penalty_after = actor.estimate_ewc_penalty(
            actor.actor_module(inputs).sum()
        )
        self.assertGreater(penalty_after.detach().item(), 0.0)

    def test_state_round_trip_preserves_reference_and_pending_fisher(
        self,
    ) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0.4, -0.3]]))

        state = OnlineEWCState(
            EWCConfig(enabled=True, fisher_decay=0.6, eps=1e-8)
        )
        named_params = state.iter_trainable_named_params(model)
        state.accumulate_fisher_from_grads(
            named_params=named_params,
            grads=(torch.tensor([[1.0, 2.0]]),),
            task_name='task_a',
        )
        state.consolidate_current_task(model, task_name='task_a')
        with torch.no_grad():
            model.weight.add_(torch.tensor([[0.2, 0.1]]))
        state.accumulate_fisher_from_grads(
            named_params=named_params,
            grads=(torch.tensor([[0.5, -1.5]]),),
            task_name='task_b',
        )

        payload = copy.deepcopy(state.state_dict())
        restored = OnlineEWCState(
            EWCConfig(enabled=True, fisher_decay=0.6, eps=1e-8)
        )
        restored.load_state_dict(payload, module=model)

        self.assertEqual(restored.pending_task_name, 'task_b')
        self.assertEqual(restored.pending_samples, 1)
        self.assertTrue(
            torch.allclose(
                restored.reference_means['weight'],
                state.reference_means['weight'],
            )
        )
        self.assertTrue(
            torch.allclose(
                restored.reference_fishers['weight'],
                state.reference_fishers['weight'],
            )
        )
        self.assertTrue(
            torch.allclose(
                restored.pending_fisher_sums['weight'],
                state.pending_fisher_sums['weight'],
            )
        )

    def test_worker_checkpoint_round_trip_preserves_ewc_runtime_state(
        self,
    ) -> None:
        model = torch.nn.Linear(2, 1, bias=False)
        actor, ewc_worker_module = self.build_ewc_actor(
            model,
            ewc_config=EWCConfig(enabled=True, fisher_decay=0.7),
        )
        actor.set_current_task('task_a')
        inputs = torch.tensor([[1.0, -1.0], [0.5, 2.0]])
        policy_loss = actor.actor_module(inputs).pow(2).sum()
        actor.estimate_ewc_penalty(policy_loss)
        actor.consolidate_current_task('task_a')
        actor.set_current_task('task_b')
        actor.estimate_ewc_penalty(actor.actor_module(inputs).sum())
        reference_penalty = actor.estimate_ewc_penalty(
            actor.actor_module(inputs).sum()
        )

        class FakeWorker(ewc_worker_module.EWCActorRolloutRefWorker):
            @property
            def rank(self):
                return 0

        worker = object.__new__(FakeWorker)
        worker._is_actor = True
        worker.actor = actor

        restored_model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            restored_model.weight.copy_(model.weight.detach())
        restored_actor, _ = self.build_ewc_actor(
            restored_model,
            ewc_config=EWCConfig(enabled=True, fisher_decay=0.7),
        )
        restored_worker = object.__new__(FakeWorker)
        restored_worker._is_actor = True
        restored_worker.actor = restored_actor

        with (
            tempfile.TemporaryDirectory() as tmpdir, mock.patch.object(
                ewc_worker_module.AsyncActorRolloutRefWorker,
                'save_checkpoint',
                autospec=True,
                return_value=None,
            ),
            mock.patch.object(
                ewc_worker_module.AsyncActorRolloutRefWorker,
                'load_checkpoint',
                autospec=True,
                return_value=None,
            ),
        ):
            ewc_worker_module.EWCActorRolloutRefWorker.save_checkpoint(
                worker,
                local_path=tmpdir,
                hdfs_path=None,
                global_step=0,
                max_ckpt_to_keep=None,
            )
            ewc_worker_module.EWCActorRolloutRefWorker.load_checkpoint(
                restored_worker,
                local_path=tmpdir,
                hdfs_path=None,
                del_local_after_load=False,
            )

        self.assertEqual(restored_actor.current_task_name, 'task_b')
        self.assertEqual(restored_actor.ewc_state.pending_task_name, 'task_b')
        self.assertEqual(restored_actor.ewc_state.pending_samples, 2)
        self.assertTrue(
            torch.allclose(
                restored_actor.ewc_state.reference_means['weight'],
                actor.ewc_state.reference_means['weight'],
            )
        )
        self.assertTrue(
            torch.allclose(
                restored_actor.ewc_state.reference_fishers['weight'],
                actor.ewc_state.reference_fishers['weight'],
            )
        )
        self.assertTrue(
            torch.allclose(
                restored_actor.ewc_state.pending_fisher_sums['weight'],
                actor.ewc_state.pending_fisher_sums['weight'],
            )
        )
        restored_penalty = restored_actor.estimate_ewc_penalty(
            restored_actor.actor_module(inputs).sum()
        )
        self.assertTrue(
            torch.allclose(
                restored_penalty,
                reference_penalty,
                atol=1e-6,
                rtol=1e-6,
            )
        )


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class FIREAlgorithmAuditTest(unittest.TestCase):
    def test_newton_schulz_matches_reference_for_tall_and_wide(self) -> None:
        torch.manual_seed(0)
        for shape in ((3, 5), (5, 3)):
            with self.subTest(shape=shape):
                matrix = torch.randn(shape)
                expected = reference_fire_newton_schulz(
                    matrix,
                    num_iters=4,
                )
                actual = newton_schulz_orthogonalize(matrix, num_iters=4)
                self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_apply_fire_reset_skips_lm_head_by_default(self) -> None:
        class ToyFireModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=False)
                self.lm_head = torch.nn.Linear(4, 4, bias=False)

        model = ToyFireModel()
        before_proj = model.proj.weight.detach().clone()
        before_lm_head = model.lm_head.weight.detach().clone()

        summary = apply_fire_reset(
            model,
            FIREConfig(enabled=True, ns_steps=3, include_lm_head=False),
        )

        self.assertTrue(summary['applied'])
        self.assertFalse(torch.equal(before_proj, model.proj.weight))
        self.assertTrue(torch.equal(before_lm_head, model.lm_head.weight))

    def test_worker_task_switch_preserves_fire_reset_contract(self) -> None:
        worker_module = load_fire_worker_module()
        apply_fire_task_switch = getattr(
            worker_module.FIREActorRolloutRefWorker,
            'apply_fire_task_switch',
            None,
        )
        if apply_fire_task_switch is None:
            raise unittest.SkipTest(
                'FIRE actor worker implementation is unavailable'
            )

        class ToyFireModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=False)
                self.lm_head = torch.nn.Linear(4, 4, bias=False)

        model = ToyFireModel()
        before_proj = model.proj.weight.detach().clone()
        before_lm_head = model.lm_head.weight.detach().clone()
        worker = SimpleNamespace(
            _is_actor=True,
            rank=0,
            fire_config=FIREConfig(
                enabled=True,
                ns_steps=3,
                include_lm_head=False,
            ),
            fire_actor_model=lambda: model,
            fire_param_context=contextlib.nullcontext,
        )

        summary = apply_fire_task_switch(worker, 'task_a', 'task_b')

        self.assertTrue(summary['applied'])
        self.assertEqual(summary['previous_task'], 'task_a')
        self.assertEqual(summary['current_task'], 'task_b')
        self.assertEqual(summary['num_reset_modules'], 1)
        self.assertIn('proj', summary['sample_modules'])
        self.assertNotIn('lm_head', summary['sample_modules'])
        self.assertFalse(torch.equal(before_proj, model.proj.weight))
        self.assertTrue(torch.equal(before_lm_head, model.lm_head.weight))


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class ReDoAlgorithmAuditTest(unittest.TestCase):
    def test_build_redo_masks_matches_reference_thresholding(self) -> None:
        activations = {
            'block': torch.tensor([0.0, 1.0, 3.0], dtype=torch.float32)
        }
        masks = build_redo_masks(activations, tau=0.5)
        self.assertTrue(
            torch.equal(
                masks['block'],
                torch.tensor([True, False, False]),
            )
        )

        zero_masks = build_redo_masks(
            {'block': torch.tensor([0.0, 1.0], dtype=torch.float32)},
            tau=0.0,
        )
        self.assertTrue(
            torch.equal(
                zero_masks['block'],
                torch.tensor([True, False]),
            )
        )

    def test_apply_redo_reset_from_masks_zeros_optimizer_state(self) -> None:
        class ToyRedoBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = torch.nn.Linear(4, 6, bias=True)
                self.up_proj = torch.nn.Linear(4, 6, bias=True)
                self.down_proj = torch.nn.Linear(6, 4, bias=False)

            def forward(self, inputs):
                hidden = torch.relu(self.gate_proj(inputs)) * self.up_proj(
                    inputs
                )
                return self.down_proj(hidden)

        model = ToyRedoBlock()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        inputs = torch.randn(8, 4)
        loss = model(inputs).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        masks = {
            '<root>': torch.tensor(
                [True, False, False, False, False, False]
            )
        }
        summary = apply_redo_reset_from_masks(
            actor_model=model,
            optimizer=optimizer,
            config=RedoConfig(enabled=True, tau=0.1),
            masks=masks,
        )

        gate_state = optimizer.state[model.gate_proj.weight]
        up_state = optimizer.state[model.up_proj.weight]
        down_state = optimizer.state[model.down_proj.weight]

        self.assertTrue(summary['applied'])
        self.assertTrue(
            torch.allclose(
                gate_state['exp_avg'][0],
                torch.zeros_like(gate_state['exp_avg'][0]),
            )
        )
        self.assertTrue(
            torch.allclose(
                up_state['exp_avg_sq'][0],
                torch.zeros_like(up_state['exp_avg_sq'][0]),
            )
        )
        self.assertTrue(
            torch.allclose(
                down_state['exp_avg'][:, 0],
                torch.zeros_like(down_state['exp_avg'][:, 0]),
            )
        )
        self.assertEqual(as_step_int(gate_state['step']), 0)
        self.assertEqual(as_step_int(up_state['step']), 0)
        self.assertEqual(as_step_int(down_state['step']), 0)

    def test_worker_task_switch_preserves_redo_reset_contract(self) -> None:
        worker_module = load_redo_worker_module()
        apply_redo_task_switch = getattr(
            worker_module.REDOActorRolloutRefWorker,
            'apply_redo_task_switch',
            None,
        )
        if apply_redo_task_switch is None:
            raise unittest.SkipTest(
                'ReDo actor worker implementation is unavailable'
            )

        class ToyRedoBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = torch.nn.Linear(4, 6, bias=True)
                self.up_proj = torch.nn.Linear(4, 6, bias=True)
                self.down_proj = torch.nn.Linear(6, 4, bias=False)

            def forward(
                self,
                input_ids,
                attention_mask=None,
                position_ids=None,
                *,
                use_cache: bool = False,
            ):
                del attention_mask, position_ids, use_cache
                hidden = torch.relu(self.gate_proj(input_ids)) * self.up_proj(
                    input_ids
                )
                return SimpleNamespace(
                    logits=self.down_proj(hidden),
                    hidden_states=hidden,
                )

        model = ToyRedoBlock()
        with torch.no_grad():
            model.gate_proj.weight[0].zero_()
            model.up_proj.weight[0].zero_()
            model.down_proj.weight[:, 0].fill_(1.0)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        inputs = torch.randn(8, 4)
        loss = model(inputs).logits.sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        batch = SimpleNamespace(
            batch={
                'input_ids': inputs,
                'attention_mask': None,
                'position_ids': None,
            }
        )
        worker = SimpleNamespace(
            _is_actor=True,
            rank=0,
            actor_optimizer=optimizer,
            redo_config=RedoConfig(
                enabled=True,
                tau=0.1,
                use_lecun_init=False,
                calibration_examples=4,
            ),
            redo_actor_model=lambda: model,
            redo_forward_module=lambda: model,
            redo_param_context=contextlib.nullcontext,
        )

        summary = apply_redo_task_switch(worker, 'task_a', 'task_b', batch)
        gate_state = optimizer.state[model.gate_proj.weight]
        up_state = optimizer.state[model.up_proj.weight]
        down_state = optimizer.state[model.down_proj.weight]

        self.assertTrue(summary['applied'])
        self.assertEqual(summary['previous_task'], 'task_a')
        self.assertEqual(summary['current_task'], 'task_b')
        self.assertGreaterEqual(summary['dormant_count'], 1)
        self.assertTrue(
            torch.allclose(
                gate_state['exp_avg'][0],
                torch.zeros_like(gate_state['exp_avg'][0]),
            )
        )
        self.assertTrue(
            torch.allclose(
                up_state['exp_avg_sq'][0],
                torch.zeros_like(up_state['exp_avg_sq'][0]),
            )
        )
        self.assertTrue(
            torch.allclose(
                down_state['exp_avg'][:, 0],
                torch.zeros_like(down_state['exp_avg'][:, 0]),
            )
        )
        self.assertEqual(as_step_int(gate_state['step']), 0)
        self.assertEqual(as_step_int(up_state['step']), 0)
        self.assertEqual(as_step_int(down_state['step']), 0)


@unittest.skipIf(torch is None, 'torch not installed in this test environment')
class MuonAlgorithmAuditTest(unittest.TestCase):
    def test_muon_update_matches_reference_for_matrix_and_conv_kernel(
        self,
    ) -> None:
        torch.manual_seed(1)
        for shape in ((2, 3), (2, 2, 2, 2)):
            with self.subTest(shape=shape):
                grad = torch.randn(shape, dtype=torch.float32)
                momentum = torch.randn_like(grad)
                actual_buffer = momentum.clone()
                expected_update, expected_buffer = reference_muon_update(
                    grad.clone(),
                    momentum.clone(),
                    beta=0.9,
                    ns_steps=3,
                    nesterov=True,
                )
                actual_update = muon_update(
                    grad.clone(),
                    actual_buffer,
                    beta=0.9,
                    ns_steps=3,
                    nesterov=True,
                )
                self.assertTrue(
                    torch.allclose(
                        actual_buffer,
                        expected_buffer,
                        atol=1e-6,
                        rtol=1e-6,
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        actual_update,
                        expected_update,
                        atol=1e-6,
                        rtol=1e-6,
                    )
                )

    def test_mixed_muon_optimizer_step_matches_reference_groups(self) -> None:
        model = ToyMixedMuonModule()
        initialize_toy_mixed_muon_model(model)
        optimizer = build_toy_mixed_muon_optimizer(model)
        grads_step1, grads_step2 = build_toy_mixed_muon_grads()

        muon_buffer = torch.zeros_like(model.linear.weight)
        adam_state = {
            'embed.weight': (
                torch.zeros_like(model.embed.weight),
                torch.zeros_like(model.embed.weight),
            ),
            'linear.bias': (
                torch.zeros_like(model.linear.bias),
                torch.zeros_like(model.linear.bias),
            ),
            'lm_head.weight': (
                torch.zeros_like(model.lm_head.weight),
                torch.zeros_like(model.lm_head.weight),
            ),
        }
        expected_params = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
        }

        adam_lr = 0.05 * 0.5
        adam_weight_decay = 0.1 * 0.25

        for step_index, grads in enumerate(
            (grads_step1, grads_step2),
            start=1,
        ):
            apply_named_grads(model, grads)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            muon_update_value, muon_buffer = reference_muon_update(
                grads['linear.weight'].clone(),
                muon_buffer,
                beta=0.85,
                ns_steps=2,
                nesterov=True,
            )
            expected_params['linear.weight'].mul_(1 - 0.05 * 0.1)
            expected_params['linear.weight'].add_(
                muon_update_value.reshape_as(expected_params['linear.weight']),
                alpha=-0.05,
            )

            for name in ('embed.weight', 'linear.bias', 'lm_head.weight'):
                exp_avg, exp_avg_sq = adam_state[name]
                (
                    adam_update_value,
                    next_avg,
                    next_avg_sq,
                ) = reference_adam_update(
                    grads[name].clone(),
                    exp_avg,
                    exp_avg_sq,
                    step=step_index,
                    betas=(0.8, 0.9),
                    eps=1e-8,
                )
                expected_params[name].mul_(1 - adam_lr * adam_weight_decay)
                expected_params[name].add_(adam_update_value, alpha=-adam_lr)
                adam_state[name] = (next_avg, next_avg_sq)

        self.assertTrue(
            torch.allclose(
                model.linear.weight.detach(),
                expected_params['linear.weight'],
                atol=1e-5,
                rtol=1e-5,
            )
        )
        self.assertTrue(
            torch.allclose(
                optimizer.state[model.linear.weight]['momentum_buffer'],
                muon_buffer,
                atol=1e-6,
                rtol=1e-6,
            )
        )

        for name, parameter in model.named_parameters():
            if name == 'linear.weight':
                continue
            self.assertTrue(
                torch.allclose(
                    parameter.detach(),
                    expected_params[name],
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=name,
            )
            exp_avg, exp_avg_sq = adam_state[name]
            state = optimizer.state[parameter]
            self.assertEqual(as_step_int(state['step']), 2)
            self.assertTrue(
                torch.allclose(
                    state['exp_avg'],
                    exp_avg,
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:exp_avg',
            )
            self.assertTrue(
                torch.allclose(
                    state['exp_avg_sq'],
                    exp_avg_sq,
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:exp_avg_sq',
            )

    def test_mixed_muon_state_round_trip_preserves_next_step(
        self,
    ) -> None:
        source_model = ToyMixedMuonModule()
        initialize_toy_mixed_muon_model(source_model)
        source_optimizer = build_toy_mixed_muon_optimizer(source_model)
        grads_step1, grads_step2 = build_toy_mixed_muon_grads()
        apply_named_grads(source_model, grads_step1)
        source_optimizer.step()
        source_optimizer.zero_grad(set_to_none=True)

        checkpoint_model_state = {
            name: parameter.detach().clone()
            for name, parameter in source_model.named_parameters()
        }
        checkpoint_optimizer_state = copy.deepcopy(
            source_optimizer.state_dict()
        )

        restored_model = ToyMixedMuonModule()
        initialize_toy_mixed_muon_model(restored_model)
        restored_optimizer = build_toy_mixed_muon_optimizer(restored_model)
        restored_model.load_state_dict(checkpoint_model_state)
        restored_optimizer.load_state_dict(checkpoint_optimizer_state)

        muon_buffer = source_optimizer.state[
            source_model.linear.weight
        ]['momentum_buffer'].detach().clone()
        adam_state = {
            'embed.weight': (
                source_optimizer.state[source_model.embed.weight][
                    'exp_avg'
                ].detach().clone(),
                source_optimizer.state[source_model.embed.weight][
                    'exp_avg_sq'
                ].detach().clone(),
            ),
            'linear.bias': (
                source_optimizer.state[source_model.linear.bias][
                    'exp_avg'
                ].detach().clone(),
                source_optimizer.state[source_model.linear.bias][
                    'exp_avg_sq'
                ].detach().clone(),
            ),
            'lm_head.weight': (
                source_optimizer.state[source_model.lm_head.weight][
                    'exp_avg'
                ].detach().clone(),
                source_optimizer.state[source_model.lm_head.weight][
                    'exp_avg_sq'
                ].detach().clone(),
            ),
        }
        expected_params = {
            name: tensor.clone()
            for name, tensor in checkpoint_model_state.items()
        }

        adam_lr = 0.05 * 0.5
        adam_weight_decay = 0.1 * 0.25

        for model, optimizer in (
            (source_model, source_optimizer),
            (restored_model, restored_optimizer),
        ):
            apply_named_grads(model, grads_step2)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        muon_update_value, muon_buffer = reference_muon_update(
            grads_step2['linear.weight'].clone(),
            muon_buffer,
            beta=0.85,
            ns_steps=2,
            nesterov=True,
        )
        expected_params['linear.weight'].mul_(1 - 0.05 * 0.1)
        expected_params['linear.weight'].add_(
            muon_update_value.reshape_as(expected_params['linear.weight']),
            alpha=-0.05,
        )
        for name in ('embed.weight', 'linear.bias', 'lm_head.weight'):
            exp_avg, exp_avg_sq = adam_state[name]
            (
                adam_update_value,
                next_avg,
                next_avg_sq,
            ) = reference_adam_update(
                grads_step2[name].clone(),
                exp_avg,
                exp_avg_sq,
                step=2,
                betas=(0.8, 0.9),
                eps=1e-8,
            )
            expected_params[name].mul_(1 - adam_lr * adam_weight_decay)
            expected_params[name].add_(adam_update_value, alpha=-adam_lr)
            adam_state[name] = (next_avg, next_avg_sq)

        for name, source_parameter in source_model.named_parameters():
            restored_parameter = dict(restored_model.named_parameters())[name]
            self.assertTrue(
                torch.allclose(
                    source_parameter.detach(),
                    restored_parameter.detach(),
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:roundtrip',
            )
            self.assertTrue(
                torch.allclose(
                    source_parameter.detach(),
                    expected_params[name],
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:reference',
            )

        source_muon_state = source_optimizer.state[source_model.linear.weight]
        restored_muon_state = restored_optimizer.state[
            restored_model.linear.weight
        ]
        self.assertTrue(
            torch.allclose(
                source_muon_state['momentum_buffer'],
                restored_muon_state['momentum_buffer'],
                atol=1e-6,
                rtol=1e-6,
            )
        )
        self.assertTrue(
            torch.allclose(
                source_muon_state['momentum_buffer'],
                muon_buffer,
                atol=1e-6,
                rtol=1e-6,
            )
        )
        for name, parameter in restored_model.named_parameters():
            if name == 'linear.weight':
                continue
            source_parameter = dict(source_model.named_parameters())[name]
            source_state = source_optimizer.state[source_parameter]
            restored_state = restored_optimizer.state[parameter]
            self.assertEqual(as_step_int(source_state['step']), 2)
            self.assertEqual(as_step_int(restored_state['step']), 2)
            self.assertTrue(
                torch.allclose(
                    source_state['exp_avg'],
                    restored_state['exp_avg'],
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:exp_avg_roundtrip',
            )
            self.assertTrue(
                torch.allclose(
                    source_state['exp_avg_sq'],
                    restored_state['exp_avg_sq'],
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:exp_avg_sq_roundtrip',
            )
            expected_avg, expected_avg_sq = adam_state[name]
            self.assertTrue(
                torch.allclose(
                    restored_state['exp_avg'],
                    expected_avg,
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:exp_avg_reference',
            )
            self.assertTrue(
                torch.allclose(
                    restored_state['exp_avg_sq'],
                    expected_avg_sq,
                    atol=1e-6,
                    rtol=1e-6,
                ),
                msg=f'{name}:exp_avg_sq_reference',
            )


class PromptReplayAlgorithmAuditTest(unittest.TestCase):
    def test_build_entries_groups_uid_scores_by_mean_pass_rate(self) -> None:
        dataset = PromptReplayDataset(FakePromptReplayDataset())
        sampler = PromptReplaySampler(
            dataset,
            {
                'shuffle': False,
                'gen_batch_size': 4,
                'sampler': {
                    'enabled': True,
                    'replay_fraction': 0.5,
                    'cooldown_steps': 2,
                    'max_reuse': 3,
                    'min_pass_rate': 0.2,
                    'max_pass_rate': 0.7,
                },
            },
        )
        rows = [dataset[0], dataset[0], dataset[1]]
        batch = FakePromptReplayBatch(
            [0.2, 0.6, 0.9],
            rows,
            uids=['shared', 'shared', 'solo'],
        )

        entries = sampler.build_entries_from_batch(batch, training_step=3)

        self.assertEqual(len(entries), 2)
        shared_entry = next(
            entry
            for entry, _ in entries
            if entry.prompt_key == build_prompt_key('task_a', 0)
        )
        self.assertAlmostEqual(shared_entry.pass_rate, 0.4)
        self.assertEqual(shared_entry.cooldown_ready_step, 5)

    def test_replay_heap_prioritizes_halfway_and_respects_reuse_limit(
        self,
    ) -> None:
        dataset = PromptReplayDataset(FakePromptReplayDataset())
        sampler = PromptReplaySampler(
            dataset,
            {
                'shuffle': False,
                'gen_batch_size': 4,
                'sampler': {
                    'enabled': True,
                    'replay_fraction': 0.5,
                    'cooldown_steps': 1,
                    'max_reuse': 1,
                    'min_pass_rate': 0.2,
                    'max_pass_rate': 0.7,
                },
            },
        )
        sampler.prompt_pass_rates.update(
            {'a': 0.49, 'b': 0.3, 'c': 0.65}
        )
        sampler.prompt_last_step.update({'a': 0, 'b': 0, 'c': 0})
        sampler.prompt_reuse_counts.update({'a': 0, 'b': 0, 'c': 1})
        for key in ('a', 'b', 'c'):
            sampler.prompt_payloads[key] = SimpleNamespace()
            entry = sampler.make_replay_heap_entry(key)
            if entry is not None:
                sampler.replay_heap.append(entry)
        heapq.heapify(sampler.replay_heap)

        self.assertEqual(
            sampler.pop_next_replay_candidate(target_step=2),
            'a',
        )
        self.assertEqual(
            sampler.pop_next_replay_candidate(target_step=2),
            'b',
        )
        self.assertIsNone(sampler.pop_next_replay_candidate(target_step=2))

    def test_cross_task_replay_cycle_preserves_source_task_and_reuse_state(
        self,
    ) -> None:
        base_dataset = FakePromptReplayDataset()
        dataset = PromptReplayDataset(base_dataset)
        sampler = PromptReplaySampler(
            dataset,
            {
                'shuffle': False,
                'gen_batch_size': 4,
                'sampler': {
                    'enabled': True,
                    'replay_fraction': 0.5,
                    'cooldown_steps': 1,
                    'max_reuse': 2,
                    'min_pass_rate': 0.2,
                    'max_pass_rate': 0.7,
                },
            },
        )

        step0_indices = sampler.next_batch_indices(batch_size=4)
        step0_rows = [dataset[index] for index in step0_indices]
        sampler.update(
            FakePromptReplayBatch(
                [0.4, 0.0, 0.95, 0.6],
                step0_rows,
                uids=['step0-0', 'step0-1', 'step0-2', 'step0-3'],
            )
        )
        key_a0 = build_prompt_key('task_a', step0_indices[0])
        key_a3 = build_prompt_key('task_a', step0_indices[3])

        base_dataset.current_task = 'task_b'
        step1_indices = sampler.next_batch_indices(batch_size=4)
        step1_rows = [dataset[index] for index in step1_indices]
        replay_rows_step1 = [
            row
            for row in step1_rows
            if row['extra_info']['prompt_replay_source'] == 'replay'
        ]
        base_rows_step1 = [
            row
            for row in step1_rows
            if row['extra_info']['prompt_replay_source'] == 'base'
        ]
        replay_keys_step1 = {
            row['extra_info']['prompt_replay_key']
            for row in replay_rows_step1
        }
        self.assertEqual(replay_keys_step1, {key_a0, key_a3})
        self.assertEqual(
            {row['extra_info']['crg_task'] for row in replay_rows_step1},
            {'task_a'},
        )
        for row in replay_rows_step1:
            self.assertNotIn('num_turns', row)
            self.assertNotIn('acc', row)
            self.assertNotIn('__num_turns__', row)
        self.assertEqual(
            {row['extra_info']['crg_task'] for row in base_rows_step1},
            {'task_b'},
        )
        task_b_key = base_rows_step1[0]['extra_info']['prompt_replay_key']
        sampler.update(
            FakePromptReplayBatch(
                [0.55, 0.45, 0.3, 0.9],
                step1_rows,
                uids=['step1-0', 'step1-1', 'step1-2', 'step1-3'],
            )
        )
        self.assertEqual(sampler.prompt_reuse_counts[key_a0], 1)
        self.assertEqual(sampler.prompt_reuse_counts[key_a3], 1)
        self.assertEqual(
            sampler.prompt_meta[key_a0],
            ('task_a', step0_indices[0]),
        )
        self.assertEqual(
            sampler.prompt_meta[key_a3],
            ('task_a', step0_indices[3]),
        )

        step2_indices = sampler.next_batch_indices(batch_size=4)
        step2_rows = [dataset[index] for index in step2_indices]
        replay_rows_step2 = [
            row
            for row in step2_rows
            if row['extra_info']['prompt_replay_source'] == 'replay'
        ]
        replay_keys_step2 = {
            row['extra_info']['prompt_replay_key']
            for row in replay_rows_step2
        }
        self.assertEqual(replay_keys_step2, {key_a0, key_a3})
        sampler.update(
            FakePromptReplayBatch(
                [0.52, 0.48, 0.95, 0.98],
                step2_rows,
                uids=['step2-0', 'step2-1', 'step2-2', 'step2-3'],
            )
        )
        self.assertEqual(sampler.prompt_reuse_counts[key_a0], 2)
        self.assertEqual(sampler.prompt_reuse_counts[key_a3], 2)
        self.assertEqual(sampler.prompt_payloads[key_a0].task_name, 'task_a')
        self.assertEqual(
            sampler.prompt_payloads[key_a0].raw_prompt[0]['content'],
            f'task_a:{step0_indices[0]}',
        )

        base_dataset.current_task = 'task_c'
        step3_indices = sampler.next_batch_indices(batch_size=4)
        step3_rows = [dataset[index] for index in step3_indices]
        replay_rows_step3 = [
            row
            for row in step3_rows
            if row['extra_info']['prompt_replay_source'] == 'replay'
        ]
        base_rows_step3 = [
            row
            for row in step3_rows
            if row['extra_info']['prompt_replay_source'] == 'base'
        ]
        replay_keys_step3 = {
            row['extra_info']['prompt_replay_key']
            for row in replay_rows_step3
        }
        self.assertEqual(replay_keys_step3, {task_b_key})
        self.assertNotIn(key_a0, replay_keys_step3)
        self.assertNotIn(key_a3, replay_keys_step3)
        self.assertEqual(
            replay_rows_step3[0]['extra_info']['crg_task'],
            'task_b',
        )
        self.assertEqual(
            {row['extra_info']['crg_task'] for row in base_rows_step3},
            {'task_c'},
        )

    def test_sampler_state_round_trip_preserves_replay_schedule(
        self,
    ) -> None:
        base_dataset = FakePromptReplayDataset()
        dataset = PromptReplayDataset(base_dataset)
        sampler = PromptReplaySampler(
            dataset,
            {
                'shuffle': True,
                'seed': 11,
                'gen_batch_size': 4,
                'sampler': {
                    'enabled': True,
                    'replay_fraction': 0.5,
                    'cooldown_steps': 1,
                    'max_reuse': 2,
                    'min_pass_rate': 0.2,
                    'max_pass_rate': 0.7,
                    'seed': 11,
                },
            },
        )

        step0_indices = sampler.next_batch_indices(batch_size=4)
        step0_rows = [dataset[index] for index in step0_indices]
        sampler.update(
            FakePromptReplayBatch(
                [0.42, 0.0, 0.95, 0.58],
                step0_rows,
                uids=['s0-0', 's0-1', 's0-2', 's0-3'],
            )
        )

        base_dataset.current_task = 'task_b'
        step1_indices = sampler.next_batch_indices(batch_size=4)
        step1_rows = [dataset[index] for index in step1_indices]
        sampler.update(
            FakePromptReplayBatch(
                [0.52, 0.48, 0.3, 0.92],
                step1_rows,
                uids=['s1-0', 's1-1', 's1-2', 's1-3'],
            )
        )

        saved_state = sampler.get_state()

        restored_base = FakePromptReplayDataset()
        restored_base.current_task = 'task_b'
        restored_dataset = PromptReplayDataset(restored_base)
        restored_sampler = PromptReplaySampler(
            restored_dataset,
            {
                'shuffle': True,
                'seed': 999,
                'gen_batch_size': 4,
                'sampler': {
                    'enabled': True,
                    'replay_fraction': 0.5,
                    'cooldown_steps': 1,
                    'max_reuse': 2,
                    'min_pass_rate': 0.2,
                    'max_pass_rate': 0.7,
                    'seed': 999,
                },
            },
        )
        restored_sampler.set_state(saved_state)

        base_dataset.current_task = 'task_c'
        restored_base.current_task = 'task_c'

        next_indices = sampler.next_batch_indices(batch_size=4)
        restored_indices = restored_sampler.next_batch_indices(batch_size=4)
        self.assertEqual(next_indices, restored_indices)

        next_rows = [dataset[index] for index in next_indices]
        restored_rows = [
            restored_dataset[index] for index in restored_indices
        ]

        def replay_signature(rows):
            return sorted(
                (
                    row['extra_info']['prompt_replay_source'],
                    row['extra_info']['crg_task'],
                    row['extra_info']['prompt_replay_key'],
                    row['raw_prompt'][0]['content'],
                )
                for row in rows
            )

        self.assertEqual(
            replay_signature(next_rows),
            replay_signature(restored_rows),
        )

        next_state = sampler.get_state()
        restored_state = restored_sampler.get_state()
        self.assertEqual(
            next_state['prompt_reuse_counts'],
            restored_state['prompt_reuse_counts'],
        )
        self.assertEqual(
            next_state['prompt_last_step'],
            restored_state['prompt_last_step'],
        )
        self.assertEqual(
            next_state['prompt_meta'],
            restored_state['prompt_meta'],
        )


if __name__ == '__main__':
    unittest.main()
