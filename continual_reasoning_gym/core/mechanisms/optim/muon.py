from __future__ import annotations

import math

import torch

EPS = 1e-7
DEFAULT_A = 3.4445
DEFAULT_B = -4.7750
DEFAULT_C = 2.0315
DEFAULT_NS_STEPS = 5
MUON_PARAM_NDIM = 2
MIN_MATRIX_NDIM = 2
CONV_KERNEL_NDIM = 4


ParamEntry = tuple[str | None, torch.nn.Parameter]


def recover_originating_module(params) -> torch.nn.Module | None:
    frame = getattr(params, 'gi_frame', None)
    code = getattr(params, 'gi_code', None)
    if frame is None or code is None or code.co_name != 'parameters':
        return None

    module = frame.f_locals.get('self')
    return module if isinstance(module, torch.nn.Module) else None


def recover_named_entries(params) -> list[ParamEntry] | None:
    module = recover_originating_module(params)
    if module is None:
        return None

    frame = getattr(params, 'gi_frame', None)
    recurse = bool(frame.f_locals.get('recurse', True))
    return list(module.named_parameters(recurse=recurse))


def normalize_entries(params) -> list[ParamEntry]:
    recovered_entries = recover_named_entries(params)
    if recovered_entries is not None:
        return recovered_entries

    normalized: list[ParamEntry] = []
    for entry in params:
        if isinstance(entry, tuple):
            name, param = entry
        else:
            name, param = None, entry
        if not isinstance(param, torch.nn.Parameter):
            raise TypeError(
                f'Expected torch.nn.Parameter, got {type(param)!r}'
            )
        normalized.append((name, param))
    return normalized


def summarize_param_entries(
    param_entries: list[ParamEntry],
    *,
    recovered_named_entries: bool,
    sample_limit: int = 12,
) -> str:
    ndim_counts: dict[int, int] = {}
    trainable_count = 0
    sample_parts: list[str] = []

    for index, (name, param) in enumerate(param_entries):
        ndim_counts[param.ndim] = ndim_counts.get(param.ndim, 0) + 1
        if param.requires_grad:
            trainable_count += 1
        if index >= sample_limit:
            continue
        sample_parts.append(
            f'{name or "<unnamed>"}:shape={tuple(param.shape)}'
            f':ndim={param.ndim}:requires_grad={param.requires_grad}'
        )

    ndim_summary = ','.join(
        f'{ndim}:{count}' for ndim, count in sorted(ndim_counts.items())
    )
    samples = '; '.join(sample_parts) if sample_parts else '<none>'
    return (
        f'recovered_named_entries={recovered_named_entries}; '
        f'total={len(param_entries)}; '
        f'trainable={trainable_count}; '
        f'ndim_counts={ndim_summary or "<empty>"}; '
        f'samples={samples}'
    )


def should_use_muon_style_update(
    name: str | None,
    param: torch.nn.Parameter,
    *,
    max_muon_aspect_ratio: float,
    max_muon_dim: int,
) -> bool:
    if not param.requires_grad:
        return False
    if param.ndim != MUON_PARAM_NDIM:
        return False

    rows, cols = param.shape
    smaller_dim = min(rows, cols)
    larger_dim = max(rows, cols)
    if smaller_dim == 0:
        return False
    if larger_dim > max_muon_dim:
        return False
    if larger_dim / smaller_dim > max_muon_aspect_ratio:
        return False

    lowered_name = (name or '').lower()
    return 'embed' not in lowered_name and 'lm_head' not in lowered_name


def split_params(
    params,
    *,
    max_muon_aspect_ratio: float,
    max_muon_dim: int,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    muon_params: list[torch.nn.Parameter] = []
    adamw_params: list[torch.nn.Parameter] = []
    for name, param in normalize_entries(params):
        if should_use_muon_style_update(
            name,
            param,
            max_muon_aspect_ratio=max_muon_aspect_ratio,
            max_muon_dim=max_muon_dim,
        ):
            muon_params.append(param)
        elif param.requires_grad:
            adamw_params.append(param)
    return muon_params, adamw_params


def build_param_groups(
    params,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = DEFAULT_NS_STEPS,
    adamw_lr: float | None = None,
    adamw_lr_ratio: float = 1.0,
    adamw_weight_decay: float | None = None,
    adamw_weight_decay_ratio: float = 1.0,
    adamw_eps: float = 1e-8,
    max_muon_aspect_ratio: float = 8.0,
    max_muon_dim: int = 65536,
) -> list[dict[str, object]]:
    recovered_entries = recover_named_entries(params)
    recovered_named_entries = recovered_entries is not None
    param_entries = (
        recovered_entries
        if recovered_entries is not None
        else normalize_entries(params)
    )
    if not param_entries:
        raise ValueError('Optimizer got an empty parameter list')
    if adamw_lr is not None and adamw_lr_ratio != 1.0:
        raise ValueError('Specify only one of adamw_lr or adamw_lr_ratio')
    if adamw_weight_decay is not None and adamw_weight_decay_ratio != 1.0:
        raise ValueError(
            'Specify only one of adamw_weight_decay or '
            'adamw_weight_decay_ratio'
        )

    if adamw_lr is None:
        adamw_lr = lr * adamw_lr_ratio
    if adamw_weight_decay is None:
        adamw_weight_decay = weight_decay * adamw_weight_decay_ratio

    muon_params, adamw_params = split_params(
        param_entries,
        max_muon_aspect_ratio=max_muon_aspect_ratio,
        max_muon_dim=max_muon_dim,
    )
    if not muon_params:
        param_summary = summarize_param_entries(
            param_entries,
            recovered_named_entries=recovered_named_entries,
        )
        raise ValueError(
            'Muon optimizer requires at least one eligible 2D parameter; '
            f'{param_summary}'
        )

    param_groups: list[dict[str, object]] = [
        {
            'params': muon_params,
            'use_muon': True,
            'lr': lr,
            'momentum': momentum,
            'weight_decay': weight_decay,
            'nesterov': nesterov,
            'ns_steps': ns_steps,
        }
    ]
    if adamw_params:
        param_groups.append(
            {
                'params': adamw_params,
                'use_muon': False,
                'lr': adamw_lr,
                'betas': tuple(betas),
                'eps': adamw_eps,
                'weight_decay': adamw_weight_decay,
            }
        )
    return param_groups


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    *,
    steps: int,
) -> torch.Tensor:
    if grad.ndim < MIN_MATRIX_NDIM:
        raise ValueError(
            'zeropower_via_newtonschulz5 expects ndim >= '
            f'{MIN_MATRIX_NDIM}, got {grad.ndim}'
        )
    x = grad.to(dtype=torch.bfloat16)
    if grad.size(-2) > grad.size(-1):
        x = x.mT

    x = x / (x.norm(dim=(-2, -1), keepdim=True) + EPS)
    for _ in range(steps):
        gram = x @ x.mT
        quintic = DEFAULT_B * gram + DEFAULT_C * gram @ gram
        x = DEFAULT_A * x + quintic @ x

    if grad.size(-2) > grad.size(-1):
        x = x.mT
    return x


def muon_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    *,
    beta: float,
    ns_steps: int,
    nesterov: bool,
) -> torch.Tensor:
    momentum_buffer.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum_buffer, beta) if nesterov else momentum_buffer
    if update.ndim == CONV_KERNEL_NDIM:
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= math.sqrt(max(1.0, update.size(-2) / update.size(-1)))
    return update.to(dtype=grad.dtype)


def adam_update(
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    step: int,
    betas: tuple[float, float],
    eps: float,
) -> torch.Tensor:
    beta1, beta2 = betas
    exp_avg.lerp_(grad, 1 - beta1)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2)
    bias_corrected_avg = exp_avg / (1 - beta1**step)
    bias_corrected_avg_sq = exp_avg_sq / (1 - beta2**step)
    return bias_corrected_avg / (bias_corrected_avg_sq.sqrt() + eps)


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.999),
        momentum: float = 0.95,
        *,
        nesterov: bool = True,
        ns_steps: int = DEFAULT_NS_STEPS,
        adamw_lr: float | None = None,
        adamw_lr_ratio: float = 1.0,
        adamw_weight_decay: float | None = None,
        adamw_weight_decay_ratio: float = 1.0,
        adamw_eps: float = 1e-8,
        max_muon_aspect_ratio: float = 8.0,
        max_muon_dim: int = 65536,
    ) -> None:
        param_groups = build_param_groups(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_lr=adamw_lr,
            adamw_lr_ratio=adamw_lr_ratio,
            adamw_weight_decay=adamw_weight_decay,
            adamw_weight_decay_ratio=adamw_weight_decay_ratio,
            adamw_eps=adamw_eps,
            max_muon_aspect_ratio=max_muon_aspect_ratio,
            max_muon_dim=max_muon_dim,
        )
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if bool(group['use_muon']):
                for param in group['params']:
                    grad = param.grad
                    if grad is None:
                        continue
                    state = self.state[param]
                    if 'momentum_buffer' not in state:
                        state['momentum_buffer'] = torch.zeros_like(param)
                    update = muon_update(
                        grad,
                        state['momentum_buffer'],
                        beta=float(group['momentum']),
                        ns_steps=int(group['ns_steps']),
                        nesterov=bool(group['nesterov']),
                    )
                    param.mul_(
                        1 - float(group['lr']) * float(group['weight_decay'])
                    )
                    param.add_(
                        update.reshape(param.shape),
                        alpha=-float(group['lr']),
                    )
                continue

            for param in group['params']:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if 'exp_avg' not in state:
                    state['exp_avg'] = torch.zeros_like(param)
                    state['exp_avg_sq'] = torch.zeros_like(param)
                    state['step'] = 0
                state['step'] += 1
                update = adam_update(
                    grad,
                    state['exp_avg'],
                    state['exp_avg_sq'],
                    step=int(state['step']),
                    betas=tuple(group['betas']),
                    eps=float(group['eps']),
                )
                param.mul_(
                    1 - float(group['lr']) * float(group['weight_decay'])
                )
                param.add_(update, alpha=-float(group['lr']))

        return loss
