"""Report for DS1: F-MNIST rate coding follows the raw pixel values. CPU only, no download.

Run with ``make test-fmnist-rate``.

Seam: ``FashionMNISTLoader`` (and ``MNISTLoader`` for comparison), with the torchvision dataset
class replaced by a few synthetic grey-level images, so the real transform chain runs on them.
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

LEVELS = [round(i * 0.1, 1) for i in range(11)]  # pixel values 0, 0.1, ..., 1.0
T = 2000
SIDE = 4


class _FakeDataset(torch.utils.data.Dataset):
    """Stands in for torchvision's FashionMNIST / MNIST: constant grey images, one per level."""

    def __init__(self, root, train=True, download=False, transform=None):
        self.transform = transform
        self.grey = [round(v * 255) for v in LEVELS]
        self.targets = list(range(len(self.grey)))  # one sample per class: nothing to split off

    def __len__(self):
        return len(self.grey)

    def __getitem__(self, i):
        img = Image.new("L", (SIDE, SIDE), self.grey[i])
        return self.transform(img), i


def _test_batch(monkeypatch, module, loader_name, dataset_attr, **kw):
    """One test batch [T, 11, 1, SIDE, SIDE] from the real loader on synthetic images."""
    mod = importlib.import_module(module)
    monkeypatch.setattr(mod, dataset_attr, _FakeDataset)
    _, _, test = getattr(mod, loader_name)(
        batch_size=len(LEVELS), T=T, num_workers=0, download=False, **kw
    )
    seed(0)
    x, _ = next(iter(test))
    return x


def test_fmnist_rate_report(monkeypatch):
    """Rate-coded F-MNIST spikes follow the raw grey level, like MNIST; direct coding keeps Normalize.
    Why it matters: Normalize before the rate encoder erased the grey levels (report M7).
    """
    asked = "make test-fmnist-rate\npytest tests/test_report_fmnist_rate.py -s"
    fm = ("datasets.fashionmnist_loader", "FashionMNISTLoader", "FashionMNIST")

    rate = _test_batch(monkeypatch, *fm)
    per_value = rate.mean(dim=(0, 2, 3, 4))  # spike rate per image
    expected = torch.tensor([round(v * 255) / 255 for v in LEVELS])  # pixel / 255
    tol = 4 * (0.25 / (T * SIDE * SIDE)) ** 0.5  # 4 sigma of the binomial worst case
    monotone = bool((per_value[1:] > per_value[:-1]).all())
    middle = per_value[1:-1]

    direct = _test_batch(monkeypatch, *fm, direct_coding=True)
    mean, std = 0.2860, 0.3530
    direct_expected = torch.tensor([(round(v * 255) / 255 - mean) / std for v in LEVELS])
    direct_img = direct[:, :, 0, 0, 0]  # [T, 11]
    direct_ok = bool(torch.allclose(direct_img[0], direct_expected, atol=1e-4)) and bool(
        (direct_img == direct_img[0]).all()
    )

    mn = _test_batch(monkeypatch, "datasets.mnist_loader", "MNISTLoader", "MNIST")
    same_chain = bool(torch.equal(rate, mn))

    show(
        "F-MNIST rate coding",
        asked,
        {
            "numbers": [
                f"spike rate at pixel value {v}: {r:.3f}" for v, r in zip(LEVELS, per_value)
            ]
            + [
                f"direct coding, value 0 -> {direct_img[0, 0]:.3f}, "
                f"value 1 -> {direct_img[0, -1]:.3f}"
            ]
        },
        {
            "spike rate per pixel value 0, 0.1, ..., 1.0: rises with the value": monotone
            and bool(((per_value - expected).abs() < tol).all()),
            "value 0 never spikes, value 1 always does": bool(
                per_value[0] == 0 and per_value[-1] == 1
            ),
            "values in between are neither 0 nor 1": bool(((middle > 0) & (middle < 1)).all()),
            "direct coding, same image: still normalised, unchanged": direct_ok,
            "MNIST and F-MNIST rate paths, same image: same transform chain": same_chain,
        },
    )
