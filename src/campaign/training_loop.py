"""
Training and evaluation loops shared across all experiment runs.

Lifted from src/LearningAlgorithms.py — no logic changes, just extracted
so experiment.py doesn't need to import the whole benchmark_runner.
"""

import time
from contextlib import contextmanager

import torch
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

from trainers.base_trainer import BaseTrainer


def _wrap(loader, desc: str, progress: bool):
    if progress and _tqdm is not None:
        return _tqdm(loader, desc=desc, leave=False, unit="batch")
    return loader


@contextmanager
def _measured(device: torch.device):
    """Time one phase and measure its peak GPU memory (EV2a).

    Yields a dict filled on exit with ``time_s`` and ``peak_memory_mb`` (None on CPU). The
    peak counter is reset on entry, so each phase reports its own peak, not the run's.
    """
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    result: dict = {}
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        if cuda:
            torch.cuda.synchronize(device)
        result["time_s"] = time.perf_counter() - t0
        result["peak_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        )


@torch.no_grad()
def measure_initial_firing_rate(
    network: torch.nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> list[float]:
    """Firing rate of each hidden layer on one training batch, before any update (NET5).

    One forward pass over the first batch (all T steps); the rate of a layer is the fraction of
    (step, sample, neuron) entries that spiked. The output layer (the last spiking layer) is left
    out. Weights, neuron state, the global RNG and the loader's shuffling generator are restored
    afterwards, so the training that follows is the same as without this pass.
    """
    from snntorch import SpikingNeuron

    layers = [m for m in network.modules() if isinstance(m, SpikingNeuron)][:-1]
    sums = [0.0] * len(layers)
    counts = [0] * len(layers)

    def make_hook(i):
        def hook(_module, _inputs, output):
            spk = output[0] if isinstance(output, (tuple, list)) else output
            sums[i] += spk.detach().float().sum().item()
            counts[i] += spk.numel()

        return hook

    handles = [m.register_forward_hook(make_hook(i)) for i, m in enumerate(layers)]
    gen = getattr(train_loader, "generator", None)
    gen_state = gen.get_state() if gen is not None else None
    was_training = network.training
    network.eval()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            data, _ = next(iter(train_loader))
            data = data.to(device)
            network.reset()
            for t in range(data.size(0)):
                network(data[t])
            network.reset()
    finally:
        for h in handles:
            h.remove()
        if gen_state is not None:
            gen.set_state(gen_state)
        network.train(was_training)
    return [s / c if c else 0.0 for s, c in zip(sums, counts)]


def train_one_epoch(
    trainer: BaseTrainer,
    train_loader: DataLoader,
    device: torch.device,
    progress: bool = False,
) -> dict[str, float]:
    """Train for one epoch (see ``_train_one_epoch``); adds ``time_s`` and ``peak_memory_mb``."""
    with _measured(device) as measured:
        out = _train_one_epoch(trainer, train_loader, device, progress)
    return {**out, **measured}


def _train_one_epoch(
    trainer: BaseTrainer,
    train_loader: DataLoader,
    device: torch.device,
    progress: bool = False,
) -> dict[str, float]:
    """
    Train for one epoch.

    Args:
        trainer:      Trainer instance implementing BaseTrainer.
        train_loader: Training DataLoader (time-major [T, B, ...]).
        device:       Torch device.

    Returns:
        {"loss": float, "accuracy": float}
    """
    trainer.network.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    non_blocking = device.type == "cuda"

    for data, target in _wrap(train_loader, "train", progress):
        # Data from loaders is already time-major [T, B, ...]
        data   = data.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)
        batch_size = data.size(1)

        trainer.reset()
        loss, pred = trainer.train_sample(data, target)

        total_loss    += loss.item() * batch_size
        total_correct += pred.eq(target.view_as(pred)).sum().item()
        total_samples += batch_size

    denom = total_samples or 1
    return {
        "loss":     total_loss    / denom,
        "accuracy": total_correct / denom,
    }


def evaluate(
    network: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    progress: bool = False,
) -> dict[str, float]:
    """Evaluate (see ``_evaluate``); returns ``{"accuracy", "time_s", "peak_memory_mb"}``."""
    with _measured(device) as measured:
        accuracy = _evaluate(network, test_loader, device, progress)
    return {"accuracy": accuracy, **measured}


@torch.no_grad()
def _evaluate(
    network: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    progress: bool = False,
) -> float:
    """
    Evaluate network accuracy on the test set.

    Args:
        network:     Trained SNN (must implement reset() and forward()).
        test_loader: Test DataLoader (time-major [T, B, ...]).
        device:      Torch device.

    Returns:
        Test accuracy as a float in [0, 1].

    Note:
        The prediction is ``network.logits()`` (the head's membrane at the final step) for every
        network. An exact tie for the maximum (in practice an all-zero membrane) counts as wrong.
    """
    network.eval()
    correct = 0
    total   = 0

    non_blocking = device.type == "cuda"

    for data, target in _wrap(test_loader, "eval", progress):
        data   = data.to(device, non_blocking=non_blocking)
        target = target.to(device, non_blocking=non_blocking)

        network.reset()
        for t in range(data.size(0)):
            network(data[t])

        logits = network.logits()
        top    = logits.max(dim=1, keepdim=True).values
        unique = (logits == top).sum(dim=1) == 1
        preds  = logits.argmax(dim=1)
        correct += (preds.eq(target) & unique).sum().item()
        total   += target.size(0)

    return correct / total if total > 0 else 0.0
