# datasets/rate.py
from __future__ import annotations
import torch
from torch.utils.data import Dataset, default_collate
from snntorch import spikegen


class Rate:
    """Rate-code a static tensor in [0,1] into spikes [T, ...] (time-major)."""
    def __init__(self, T: int):
        self.T = T

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # x is typically [C,H,W] for images
        # x is typically [D] for fully-connected layers
        return spikegen.rate(x, num_steps=self.T)


# Fixed constant, independent of the run seed: every run encodes the test set the same way.
TEST_ENCODING_SEED = 20240


class FixedRateDataset(Dataset):
    """Rate-code a static test set once per sample, with a per-sample seeded generator.

    Sample i is encoded with ``torch.Generator().manual_seed(TEST_ENCODING_SEED + i)``, so its spike
    tensor is a pure function of (image, T, i): the same for every epoch, trainer, run seed, worker
    count and machine, and it never touches the global RNG. This is the "seed the augmentation per
    index" idiom for deterministic evaluation (the Bernoulli draw is the one of
    ``snntorch.spikegen.rate``, which takes no generator, so it is redrawn here with one).

    ``base`` must yield ``(tensor in [0,1], target)`` (build it with ``transform=ToTensor()``).
    """
    def __init__(self, base: Dataset, T: int, seed: int = TEST_ENCODING_SEED):
        self.base = base
        self.T = T
        self.seed = seed

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        g = torch.Generator().manual_seed(self.seed + int(i))
        probs = x.unsqueeze(0).expand(self.T, *x.shape)
        return torch.bernoulli(probs, generator=g), y


class DirectCoding:
    """Temporal expansion for SNN direct (analog) coding.

    Replicates a normalised frame across T timesteps, producing [T, C, H, W].
    The SNN processes the same continuous values at every timestep; temporal
    integration is handled by the network's membrane dynamics rather than by
    stochastic input encoding.

    Args:
        T (int): Number of timesteps to repeat the frame across.
    """
    def __init__(self, T: int) -> None:
        self.T = T

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0).repeat(self.T, 1, 1, 1)


def time_major_collate(batch):
    """Collate a batch and transpose data from [B, T, ...] -> [T, B, ...]."""
    data, targets = default_collate(batch)
    return data.transpose(0, 1), targets