"""Report for the per-dataset preprocessing options (R1.5): ``augment`` and ``denoise``. CPU, no download.

Run with ``make test-preprocessing``.

Seam: the loaders, with their torchvision / tonic dataset class replaced by a tiny synthetic one, and
``datasets.event_frames.ShiftFlip``. Checks that augmentation is off by default, touches only the
training split, keeps the old direct-coding pipeline when switched on, and that ``denoise: 0`` turns
the event denoising off and names the cache accordingly.
"""

import importlib
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import RandomCrop, RandomHorizontalFlip

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import test_report_cache_key as events  # its synthetic tonic datasets

# loader module, loader function, torchvision class, image side, horizontal flip expected
STATIC = {
    "mnist": ("datasets.mnist_loader", "MNISTLoader", "MNIST", 28, False),
    "fashionmnist": ("datasets.fashionmnist_loader", "FashionMNISTLoader", "FashionMNIST", 28, False),
    "svhn": ("datasets.svhn_loader", "SVHNLoader", "SVHN", 32, False),
    "cifar10": ("datasets.cifar10_loader", "CIFAR10Loader", "CIFAR10", 32, True),
}


class _FakeImages(torch.utils.data.Dataset):
    """Stands in for a torchvision dataset: grey images of the right side, 3 classes."""

    side = 28
    mode = "L"

    def __init__(self, root, train=True, download=False, transform=None, split=None):
        self.transform = transform
        self.targets = [i % 3 for i in range(30)]
        self.labels = self.targets  # SVHN's name for it

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        return self.transform(Image.new(self.mode, (self.side, self.side), 40 + i)), self.targets[i]


def _transform_types(loader):
    """Transform classes of a loader's dataset (through Subset and FixedRateDataset wrappers)."""
    ds = loader.dataset
    while not hasattr(ds, "transform"):
        ds = getattr(ds, "dataset", None) or getattr(ds, "base")
    return [type(t) for t in ds.transform.transforms] if hasattr(ds.transform, "transforms") else [type(ds.transform)]


def _static(monkeypatch, name, **kw):
    module, fn, cls, side, _ = STATIC[name]
    mod = importlib.import_module(module)
    fake = type("Fake", (_FakeImages,), {"side": side, "mode": "RGB" if side == 32 else "L"})
    monkeypatch.setattr(mod, cls, fake)
    return getattr(mod, fn)(batch_size=4, T=3, num_workers=0, download=False, **kw)


def _shift_of(out, x):
    """The (dy, dx) and flip that turn x into out, or None."""
    from datasets.event_frames import ShiftFlip  # noqa: F401  (same module as the class under test)

    h, w = x.shape[-2:]
    for flip in (False, True):
        for dy in range(-(h // 8), h // 8 + 1):
            for dx in range(-(w // 8), w // 8 + 1):
                ref = torch.zeros_like(x)
                ref[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
                    x[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
                if flip:
                    ref = ref.flip(-1)
                if torch.equal(ref, out):
                    return dy, dx, flip
    return None


def test_preprocessing_report(monkeypatch, tmp_path):
    from datasets.event_frames import Augmented, ShiftFlip

    seed(0)
    asked = "make test-preprocessing\npytest tests/test_report_preprocessing.py -s"
    checks, numbers = {}, []

    # 1. Static images: off by default, the old direct-coding pipeline when on, train split only.
    for name, (_, _, _, _, flip) in STATIC.items():
        aug = [RandomCrop, RandomHorizontalFlip] if flip else [RandomCrop]
        for direct in (True, False):
            off_train, off_val, _ = _static(monkeypatch, name, direct_coding=direct)
            on_train, on_val, on_test = _static(monkeypatch, name, direct_coding=direct, augment=True)
            types = _transform_types(on_train)
            numbers.append(f"{name}, {'direct' if direct else 'rate'}, augment on: "
                           + " -> ".join(t.__name__ for t in types))
            checks[f"{name}, {'direct' if direct else 'rate'} coding: no crop or flip by default"] = \
                not set(aug) & set(_transform_types(off_train))
            checks[f"{name}, {'direct' if direct else 'rate'} coding, augment: true -> "
                   f"{' + '.join(t.__name__ for t in aug)} first, train split only"] = (
                types[:len(aug)] == aug and RandomCrop not in types[len(aug):]
                and not set(aug) & set(_transform_types(on_val) + _transform_types(on_test)))
            x, _ = next(iter(on_train))
            key = f"{name}: augmented batch is time-major [T = 3, B, C, H, W]"
            checks[key] = checks.get(key, True) and x.dim() == 5 and x.shape[0] == 3

    # 2. ShiftFlip: one shift for the whole recording, at most 1/8 of the side, zeros shifted in.
    frames = torch.rand(5, 2, 16, 24) + 0.1  # no zeros, so a shift is visible
    found = [_shift_of(ShiftFlip()(frames), frames) for _ in range(40)]
    found_flip = [_shift_of(ShiftFlip(flip=True)(frames), frames) for _ in range(40)]
    numbers.append(f"ShiftFlip on [5, 2, 16, 24], 40 draws: shifts {sorted({f[:2] for f in found if f})[:6]} ...")
    checks["ShiftFlip(): every output is the input shifted by |dy| <= 2, |dx| <= 3, same for all frames, no flip"] = \
        all(f is not None and not f[2] for f in found)
    checks["ShiftFlip(): the shift varies between draws"] = len({f[:2] for f in found}) > 1
    checks["ShiftFlip(flip=True): flipped and unflipped outputs both occur"] = \
        all(f is not None for f in found_flip) and {f[2] for f in found_flip} == {True, False}
    wrapped = Augmented([(frames, 7)], ShiftFlip())
    checks["Augmented: label unchanged"] = wrapped[0][1] == 7

    # 3. Event loaders: augment wraps only the training split; denoise 0 = off, in the cache name too.
    for name in ("dvsgesture", "dvscifar10", "nmnist"):
        module, cls, folder, sensor, fn, has_y = events.DATASETS[name]
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, cls, events._fake_class(sensor, has_y))
        if name == "dvscifar10":
            monkeypatch.setattr(mod, "split_indices", lambda recs, split: (list(range(7)), [7], [8, 9]))
        extra = {} if name == "nmnist" else {"resolution": None}
        root = tmp_path / name
        train, val, test = getattr(mod, fn)(batch_size=1, T=4, num_workers=0, seed=0, data_root=str(root),
                                            augment=True, denoise=0, **extra)
        checks[f"{name}, augment: true -> training split wrapped in ShiftFlip"
               + (" with flip" if name == "dvscifar10" else " (no flip)")] = (
            isinstance(train.dataset, Augmented) and train.dataset.augment.flip == (name == "dvscifar10")
            and not isinstance(val.dataset, Augmented) and not isinstance(test.dataset, Augmented))
        next(iter(test))  # writes the cache
        caches = events._folders(root, folder)
        numbers.append(f"{name}, denoise 0: cache folders {caches}")
        checks[f"{name}, denoise: 0 -> cache folder says dnnone"] = bool(caches) and all("dnnone" in c for c in caches)
        default_train, _, _ = getattr(mod, fn)(batch_size=1, T=4, num_workers=0, seed=0,
                                              data_root=str(tmp_path / f"{name}_default"), **extra)
        checks[f"{name}, default: no augmentation"] = not isinstance(default_train.dataset, Augmented)

    show("Preprocessing options", asked, {"numbers": numbers}, checks)
