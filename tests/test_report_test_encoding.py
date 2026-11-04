"""Report for DS6: the rate-coded test set has one fixed encoding. CPU only, no download.

Run with ``make test-test-encoding``.

Seam: ``FashionMNISTLoader`` (MNIST, CIFAR-10 and SVHN share the same helper), with the
torchvision dataset class replaced by a few synthetic grey images, so the real transform chain runs.
"""

import importlib
import sys
from pathlib import Path

import torch
from PIL import Image

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

T = 50
SIDE = 6
N = 8


class _FakeDataset(torch.utils.data.Dataset):
    """Stands in for torchvision's FashionMNIST: mid grey images, so spikes are random."""

    def __init__(self, root, train=True, download=False, transform=None):
        self.transform = transform
        self.grey = [60 + 20 * i for i in range(N)]
        self.targets = list(range(N))  # one sample per class: nothing to split off

    def __len__(self):
        return N

    def __getitem__(self, i):
        img = Image.new("L", (SIDE, SIDE), self.grey[i])
        return self.transform(img), i


def _loaders(monkeypatch, run_seed, num_workers=0):
    mod = importlib.import_module("datasets.fashionmnist_loader")
    monkeypatch.setattr(mod, "FashionMNIST", _FakeDataset)
    return mod.FashionMNISTLoader(
        batch_size=N, T=T, seed=run_seed, num_workers=num_workers, download=False
    )


def _first(loader):
    return next(iter(loader))[0]


def test_test_encoding_report(monkeypatch):
    """The rate-coded test set is the same tensor for every epoch, trainer, seed and worker setup.
    Why it matters: the test Bernoulli draws used the global RNG, so accuracy was measured on a
    different input every epoch and for every trainer (report D5).
    """
    asked = "make test-test-encoding\npytest tests/test_report_test_encoding.py -s"

    seed(42)
    _, _, test = _loaders(monkeypatch, 42)
    first = _first(test)
    second = _first(test)  # next epoch of the same loader
    epochs_same = bool(torch.equal(first, second))

    seed(1)
    _, _, test_a = _loaders(monkeypatch, 42)
    torch.rand(1000)  # trainer A consumes global randomness before evaluating
    a = _first(test_a)
    seed(1)
    _, _, test_b = _loaders(monkeypatch, 42)
    torch.rand(7)  # trainer B consumes a different amount
    b = _first(test_b)
    trainers_same = bool(torch.equal(a, b))

    seed(42)
    _, _, t42 = _loaders(monkeypatch, 42)
    x42 = _first(t42)
    seed(43)
    _, _, t43 = _loaders(monkeypatch, 43)
    x43 = _first(t43)
    seeds_same = bool(torch.equal(x42, x43))

    seed(42)
    tr42, _, _ = _loaders(monkeypatch, 42)
    y42 = _first(tr42)
    seed(43)
    tr43, _, _ = _loaders(monkeypatch, 43)
    y43 = _first(tr43)
    train_diff = not bool(torch.equal(y42, y43))

    seed(42)
    _, _, t_w0 = _loaders(monkeypatch, 42, num_workers=0)
    w0 = _first(t_w0)
    seed(42)
    _, _, t_w2 = _loaders(monkeypatch, 42, num_workers=2)
    w2 = _first(t_w2)
    workers_same = bool(torch.equal(w0, w2))

    rate = first.mean(dim=(0, 2, 3, 4))
    show(
        "Fixed test encoding",
        asked,
        {
            "numbers": [
                f"test batch shape {tuple(first.shape)} (T, B, C, H, W), all values 0 or 1: "
                f"{bool(((first == 0) | (first == 1)).all())}",
                f"spike rate per image: {[round(float(r), 2) for r in rate]}",
                f"spikes differing, test seed 42 vs 43: {int((x42 != x43).sum())}",
                f"spikes differing, train seed 42 vs 43: {int((y42 != y43).sum())}",
            ]
        },
        {
            "same test sample, two epochs: identical spike tensor": epochs_same,
            "same test sample, after two different amounts of global RNG use: identical": (
                trainers_same
            ),
            "same test sample, run seeds 42 and 43: identical": seeds_same,
            "train sample, run seeds 42 and 43: different": train_diff,
            "with and without worker processes: identical": workers_same,
        },
    )
