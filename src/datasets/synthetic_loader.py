"""Synthetic spike dataset: the worked example of a custom dataloader (R2.4), and a dataset that needs no download.

Each class has its own fixed firing-rate pattern over ``n_features`` input channels; a sample is a Bernoulli spike
train drawn from its class pattern at every one of ``T`` steps. A network can learn it in a few epochs on a CPU,
so it is used by ``examples/custom_dataloader.yaml`` and for quick smoke runs.

What makes a dataloader fit the contract (copy this file to add your own):
  1. A function with explicit keyword arguments (no ``**kwargs``): ``batch_size``, ``T`` and ``seed`` (the run seed,
     passed by the framework), plus the dataset's own settings. Every key of the dataset's default YAML must be one
     of them; the campaign check refuses anything else.
  2. It returns three loaders, ``(train, validation, test)``, whose batches are time-major: data ``[T, B, ...]``,
     targets ``[B]`` (``datasets.rate.time_major_collate`` does the transpose).
  3. Validation is carved from the training data with a fixed split that does not depend on the run seed
     (``datasets.validation_split.stratified_split``), so every trial and every seed is selected on the same samples.
  4. Registered in ``src/datasets/__init__.py`` (``LOADER_REGISTRY["synthetic_spikes"] = SyntheticSpikesLoader``), with a
     default YAML ``config/default/datasets/synthetic_spikes.yaml`` that declares ``supported_net_types``: the network types
     that can consume its inputs (a flat vector per step feeds ``fc`` and ``rec``, not ``conv``).
  5. Each network YAML that should run on it has a ``synthetic_spikes:`` section with the input shape and class count.
Check it with ``python3 src/campaign/contract_check.py --dataset synthetic_spikes --load``.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from datasets.rate import time_major_collate
from datasets.validation_split import eval_loader, stratified_split

PATTERN_SEED = 0  # the class patterns are part of the dataset, not of the run


def SyntheticSpikesLoader(
    batch_size: int,
    T: int,
    seed: int | None = None,
    n_features: int = 40,
    n_classes: int = 4,
    n_train: int = 1024,
    n_test: int = 256,
    max_rate: float = 0.3,  # largest firing probability per step in a class pattern
    num_workers: int = 0,
    pin_memory: bool = False,
):
    """Train/validation/test loaders of class-dependent Bernoulli spike trains, ``[T, B, n_features]`` per batch."""
    patterns = torch.rand(n_classes, n_features, generator=torch.Generator().manual_seed(PATTERN_SEED)) * max_rate

    def draw(n: int, split_seed: int) -> TensorDataset:
        g = torch.Generator().manual_seed(split_seed)
        labels = torch.arange(n) % n_classes
        spikes = (torch.rand(n, T, n_features, generator=g) < patterns[labels].unsqueeze(1)).float()  # [N, T, F]
        return TensorDataset(spikes, labels)

    full_train, test = draw(n_train, 1), draw(n_test, 2)
    train_idx, val_idx = stratified_split(full_train.tensors[1].tolist(), fraction=0.1)

    train = DataLoader(
        Subset(full_train, train_idx),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=None if seed is None else torch.Generator().manual_seed(seed),
        collate_fn=time_major_collate,
    )
    validation = eval_loader(Subset(full_train, val_idx), batch_size, num_workers, pin_memory)
    return train, validation, eval_loader(test, batch_size, num_workers, pin_memory)
