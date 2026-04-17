from __future__ import annotations

from continual_reasoning_gym.data.crl_datasets import (
    CrlTaskSwitchingDataset,
    prepare_crl_datasets,
)
from continual_reasoning_gym.integration.substrate_bridge import prepare_upstream_datasets


def prepare_datasets(config, tokenizer, valid_ratio=0.1):
    if bool(config.get('crl', {}).get('enabled', False)):
        return prepare_crl_datasets(
            config=config,
            tokenizer=tokenizer,
            valid_ratio=float(valid_ratio),
        )
    return prepare_upstream_datasets(config, tokenizer, valid_ratio)


__all__ = [
    'CrlTaskSwitchingDataset',
    'prepare_crl_datasets',
    'prepare_datasets',
]
