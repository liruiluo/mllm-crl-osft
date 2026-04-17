"""SplitLoRA PEFT layer implementations."""

from __future__ import annotations

try:
    import math

    import torch
    from peft.tuners.lora.layer import Linear as PeftLoraLinear
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    PeftLoraLinear = None

from continual_reasoning_gym.core.adapters.splitlora.utils import compute_splitlora_basis

if PeftLoraLinear is not None:
    from continual_reasoning_gym.core.adapters.splitlora.peft_patch import (
        splitlora_patch_state,
    )

    class SplitLoRALinear(PeftLoraLinear):
        """PEFT custom linear layer for the SplitLoRA task lifecycle."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            config = splitlora_patch_state.settings
            self._splitlora_config = config
            feature_sample_size = (
                max(1, int(config.feature_sample_size)) if config else 64
            )
            self._splitlora_feature_sample_per_step = (
                max(1, int(config.feature_sample_per_step))
                if config
                else 16
            )
            self._splitlora_max_basis_size = (
                max(0, int(config.max_basis_size)) if config else 32
            )
            self._splitlora_basis_cap_policy = (
                str(config.basis_cap_policy) if config else 'tail'
            )
            self.register_buffer(
                'splitlora_feature_basis',
                torch.empty(self.in_features, 0),
                persistent=True,
            )
            self.register_buffer(
                'splitlora_feature_samples',
                torch.zeros(
                    feature_sample_size,
                    self.in_features,
                    dtype=torch.float16,
                ),
                persistent=True,
            )
            self.register_buffer(
                'splitlora_num_feature_samples',
                torch.zeros((), dtype=torch.long),
                persistent=True,
            )
            self.register_buffer(
                'splitlora_seen_tokens',
                torch.zeros((), dtype=torch.long),
                persistent=True,
            )
            self.register_buffer(
                'splitlora_collect_stats',
                torch.zeros((), dtype=torch.bool),
                persistent=True,
            )
            self.register_buffer(
                'splitlora_cur_matrix',
                torch.zeros(
                    self.in_features,
                    self.in_features,
                    dtype=torch.float32,
                ),
                persistent=False,
            )
            self.register_buffer(
                'splitlora_last_task_index',
                torch.full((), -1, dtype=torch.long),
                persistent=True,
            )
            self._configure_projection_trainability(adapter_name='default')

        def forward(self, *args, **kwargs):
            if args:
                self._maybe_collect_features(args[0])
            return super().forward(*args, **kwargs)

        @property
        def splitlora_active_adapters(self) -> tuple[str, ...]:
            return tuple(self.active_adapters)

        def prepare_for_task(
            self,
            task_index: int,
            adapter_name: str = 'default',
            *,
            reset_adapter: bool = True,
        ) -> None:
            self.set_adapter(adapter_name, inference_mode=False)
            self._reset_feature_stats()
            self.splitlora_collect_stats.fill_(1)
            self.splitlora_last_task_index.fill_(int(task_index))

            if reset_adapter:
                lora_a = self.lora_A[adapter_name].weight
                lora_b = self.lora_B[adapter_name].weight
                if (
                    self._subspace_updates_enabled()
                    and task_index > 0
                    and self.splitlora_feature_basis.numel() > 0
                ):
                    self._initialize_from_feature_basis(
                        task_index=task_index,
                        adapter_name=adapter_name,
                    )
                else:
                    nn.init.kaiming_uniform_(lora_a, a=math.sqrt(5))
                nn.init.zeros_(lora_b)
                if self.lora_bias.get(adapter_name, False):
                    nn.init.zeros_(self.lora_B[adapter_name].bias)

            self._configure_projection_trainability(adapter_name=adapter_name)

        def finalize_for_task(
            self,
            task_index: int,
            adapter_name: str = 'default',
        ) -> dict[str, object]:
            self.set_adapter(adapter_name, inference_mode=True)
            self._merge_adapter_into_base(adapter_name=adapter_name)

            num_samples = int(self.splitlora_num_feature_samples.item())
            base_weight = self.get_base_layer().weight
            if self._subspace_updates_enabled():
                basis, summary = compute_splitlora_basis(
                    self.splitlora_cur_matrix,
                    alpha=float(self._splitlora_config.split_alpha)
                    if self._splitlora_config
                    else 20.0,
                    task_index=task_index,
                    max_basis_size=self._splitlora_max_basis_size,
                    basis_cap_policy=self._splitlora_basis_cap_policy,
                )
                base_weight = self.get_base_layer().weight
                self.splitlora_feature_basis = basis.to(
                    device=base_weight.device,
                    dtype=base_weight.dtype,
                )
                summary['num_samples'] = num_samples
            else:
                self.splitlora_feature_basis = torch.empty(
                    self.in_features,
                    0,
                    device=base_weight.device,
                    dtype=base_weight.dtype,
                )
                summary = {
                    'basis_dim': 0,
                    'num_samples': num_samples,
                    'split_index': -1,
                    'retained_energy': 0.0,
                }
            self._reset_feature_stats()
            self.splitlora_collect_stats.fill_(0)
            return summary

        def describe_splitlora_state(self) -> dict[str, object]:
            return {
                'basis_dim': int(self.splitlora_feature_basis.shape[1]),
                'num_samples': int(self.splitlora_num_feature_samples.item()),
                'seen_tokens': int(self.splitlora_seen_tokens.item()),
                'task_index': int(self.splitlora_last_task_index.item()),
            }

        def _merge_adapter_into_base(self, adapter_name: str) -> None:
            base_layer = self.get_base_layer()
            delta_weight = self.get_delta_weight(adapter_name)
            base_layer.weight.data += delta_weight.to(base_layer.weight.dtype)
            if self.lora_bias.get(adapter_name, False):
                base_bias = getattr(base_layer, 'bias', None)
                if base_bias is None:
                    raise RuntimeError(
                        'Cannot merge SplitLoRA bias into a base layer '
                        'without bias.'
                    )
                base_bias.data += (
                    self.lora_B[adapter_name].bias * self.scaling[adapter_name]
                ).to(base_bias.dtype)

        def _configure_projection_trainability(
            self,
            adapter_name: str,
        ) -> None:
            if (
                adapter_name not in self.lora_A
                or adapter_name not in self.lora_B
            ):
                return
            self.lora_A[adapter_name].weight.requires_grad_(
                requires_grad=False
            )
            self.lora_B[adapter_name].weight.requires_grad_(
                requires_grad=True
            )
            if self.lora_bias.get(adapter_name, False):
                self.lora_B[adapter_name].bias.requires_grad_(
                    requires_grad=True
                )

        def _initialize_from_feature_basis(
            self,
            task_index: int,
            adapter_name: str,
        ) -> None:
            basis = self.splitlora_feature_basis
            if basis.numel() == 0:
                return
            lora_a = self.lora_A[adapter_name].weight
            rank = int(lora_a.shape[0])
            random_coeffs = torch.randn(
                basis.shape[1],
                rank,
                device=lora_a.device,
                dtype=lora_a.dtype,
            )
            init_matrix = basis.to(device=lora_a.device, dtype=lora_a.dtype)
            init_matrix = init_matrix @ random_coeffs
            init_norm = init_matrix.norm()
            if init_norm > 0:
                target_norm = lora_a.data.norm().clamp_min(1e-6)
                init_matrix = (
                    init_matrix
                    / init_norm
                    * target_norm
                    * (1.0 / (task_index + 1))
                )
                lora_a.data.copy_(init_matrix.transpose(0, 1))

        def _maybe_collect_features(self, x) -> None:
            if not bool(self.splitlora_collect_stats.item()):
                return
            if not torch.is_tensor(x):
                return
            if x.ndim == 0 or x.shape[-1] != self.in_features:
                return

            flat = x.detach().reshape(-1, x.shape[-1])
            if flat.shape[0] == 0:
                return

            flat = flat.to(dtype=torch.float32)
            current = int(self.splitlora_num_feature_samples.item())
            batch_count = int(flat.shape[0])
            updated = (
                self.splitlora_cur_matrix * current
                + flat.transpose(0, 1) @ flat
            ) / max(current + batch_count, 1)
            self.splitlora_cur_matrix.copy_(updated)
            self.splitlora_num_feature_samples.add_(batch_count)
            self.splitlora_seen_tokens.add_(batch_count)

        def _reset_feature_stats(self) -> None:
            self.splitlora_feature_samples.zero_()
            self.splitlora_num_feature_samples.zero_()
            self.splitlora_seen_tokens.zero_()
            self.splitlora_cur_matrix.zero_()

        def _subspace_updates_enabled(self) -> bool:
            if self._splitlora_config is None:
                return True
            return bool(self._splitlora_config.enable_subspace_updates)

else:

    class SplitLoRALinear:  # pragma: no cover
        def __init__(self, *args, **kwargs) -> None:
            raise RuntimeError(
                'peft and torch are required to construct SplitLoRALinear'
            )
