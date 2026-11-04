"""Report for DS5: an event dataset's disk cache can never serve frames built with other settings.
CPU only, synthetic events, no download, a few seconds.

Run with ``make test-cache-key``.

Seam: ``datasets.event_cache.cache_location`` (the one shared helper that names the cache folder) and
the four event loaders (``DVSGestureLoader``, ``DVSCifar10Loader``, ``NMNISTLoader``, ``SHDLoader``),
each run with its tonic dataset class replaced by a tiny synthetic one that makes events from the
sample index. Frames are compared through the loaders' test DataLoader.
"""

import importlib
import inspect
import sys
from pathlib import Path

import numpy as np
import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

T = 4
N = 10  # samples per fake split (DVS-CIFAR10: 10 in total, split 9 / 1)

# name -> (loader module, tonic class it imports, folder under data_root, sensor size, loader function,
#          old T-only cache folders, events have a y field)
DATASETS = {
    "dvsgesture": ("datasets.dvsgesture_loader", "DVSGesture", "DVSGesture", (16, 16, 2), "DVSGestureLoader", True),
    "dvscifar10": ("datasets.dvscifar10_loader", "CIFAR10DVS", "DVSCIFAR10", (16, 16, 2), "DVSCifar10Loader", True),
    "nmnist": ("datasets.nmnist_loader", "NMNIST", "NMNIST", (16, 16, 2), "NMNISTLoader", True),
    "shd": ("datasets.shd_loader", "_SHDFixed", "SHD", (20, 1, 1), "SHDLoader", False),
}
# where each loader used to cache, relative to <folder>/cache (T only)
OLD_LOCATIONS = {
    "dvsgesture": [f"train_T{T}", f"test_T{T}"],
    "dvscifar10": [f"T{T}"],
    "nmnist": [f"train_T{T}", f"test_T{T}"],
    "shd": [f"train_T{T}", f"test_T{T}"],
}


def _events(i: int, sensor, has_y: bool):
    """Deterministic events for sample i, with repeated hits."""
    from tonic.io import make_structured_array

    rng = np.random.default_rng(i)
    n = 300
    x = rng.integers(0, sensor[0], n)
    t = np.sort(rng.integers(0, 100_000, n))
    p = rng.integers(0, sensor[2], n)
    if has_y:
        y = rng.integers(0, sensor[1], n)
        dt = np.dtype([("x", "<i4"), ("y", "<i4"), ("t", "<i4"), ("p", "<i4")])
        return make_structured_array(x, y, t, p, dtype=dt)
    dt = np.dtype([("x", "<i4"), ("t", "<i4"), ("p", "<i4")])
    return make_structured_array(x, t, p, dtype=dt)


def _fake_class(sensor, has_y: bool):
    class Fake:
        sensor_size = sensor

        def __init__(self, save_to=None, train=True, transform=None):
            self.transform = transform
            self.offset = 0 if train else 1000
            self.data = [f"cls/r{i}.aedat4" for i in range(N)]  # DVS-CIFAR10 reads its recording list
            self.targets = [i % 3 for i in range(N)]  # the loaders read the classes to split off validation

        def __len__(self):
            return N

        def __getitem__(self, i):
            ev = _events(self.offset + i, sensor, has_y)
            return (self.transform(ev) if self.transform else ev), i % 3

    return Fake


def _test_frames(loader_fn, root, use_cache, **extra):
    # the fake sensors are tiny: keep their own size (DS3's DVS defaults would be an upscale)
    if "resolution" in inspect.signature(loader_fn).parameters:
        extra = {"resolution": None, **extra}
    _, _, test = loader_fn(
        batch_size=1, T=T, num_workers=0, seed=0, data_root=str(root), use_cache=use_cache, **extra
    )
    return torch.cat([x for x, _ in test], dim=1)


def _folders(root, folder):
    c = Path(root) / folder / "cache"
    return sorted(p.name for p in c.iterdir()) if c.exists() else []


class _Ones:
    """A dataset of all-ones frames: stands in for stale frames cached under the old key."""

    def __init__(self, shape):
        self.shape = shape

    def __len__(self):
        return N

    def __getitem__(self, i):
        return torch.ones(self.shape), 0


def test_cache_key_report(monkeypatch, tmp_path):
    """Same settings, same folder; any setting changed, another folder; the old T-only folder is
    never read; cache off and cache on give identical frames, on all four event loaders.
    Why it matters: a stale cache would silently feed new frames from old settings (DS5, D10, D11).
    """
    from datasets.event_cache import cache_location
    from tonic import DiskCachedDataset

    seed(0)
    asked = "make test-cache-key\npytest tests/test_report_cache_key.py -s"
    base = dict(split="train", T=T, binning="n_time_bins", resolution=(32, 32), denoise=10000)
    root = tmp_path / "ds"

    # 1. same settings twice, and each setting changed in turn
    first = cache_location(root, **base)
    second = cache_location(root, **base)
    changed = {
        "split": dict(base, split="test"),
        "T": dict(base, T=T + 1),
        "binning": dict(base, binning="time_window"),
        "resolution": dict(base, resolution=(48, 48)),
        "denoise": dict(base, denoise=None),
        "version": dict(base, version=999),
    }
    locations = {k: cache_location(root, **v) for k, v in changed.items()}
    all_distinct = len({first, *locations.values()}) == 1 + len(changed)

    # 2. the four loaders: cache off, old-style cache planted with ones, cache on twice
    per_ds = {}
    for name, (module, attr, folder, sensor, fn, has_y) in DATASETS.items():
        with monkeypatch.context() as mp:
            mod = importlib.import_module(module)
            mp.setattr(mod, attr, _fake_class(sensor, has_y))
            if name == "dvscifar10":  # tiny split file: 8 train, 1 val, 1 test (DS4 reads the split from a file)
                tiny = tmp_path / "tiny_split.txt"
                tiny.write_text(
                    "".join(f"{'train' if i < N - 2 else 'val' if i == N - 2 else 'test'} cls/r{i}.aedat4\n" for i in range(N))
                )
                mp.setattr(mod, "SPLIT_FILE", tiny)
            loader_fn = getattr(mod, fn)
            droot = tmp_path / name
            extra = dict(bin_width=1.0 / T) if name == "shd" else {}  # SHD: T = duration / bin width
            off = _test_frames(loader_fn, droot, use_cache=False, **extra)
            shape = (T,) + tuple(off.shape[2:])
            for sub in OLD_LOCATIONS[name]:
                stale = DiskCachedDataset(_Ones(shape), cache_path=str(droot / folder / "cache" / sub))
                for i in range(N):
                    stale[i]
            on = _test_frames(loader_fn, droot, use_cache=True, **extra)  # builds the new cache
            again = _test_frames(loader_fn, droot, use_cache=True, **extra)  # read back from it
            per_ds[name] = dict(
                off=off,
                on=on,
                again=again,
                folders=_folders(droot, folder),
                stale_read=bool(on.eq(1).all()),
            )

    new_folders = {
        n: [f for f in v["folders"] if f not in OLD_LOCATIONS[n]] for n, v in per_ds.items()
    }

    show(
        "cache key",
        asked,
        {
            "in": [f"synthetic events for {', '.join(DATASETS)}; T={T}; base settings {base}"],
            "through": [f"{k:10s} -> {v.name}" for k, v in {"base": first, **locations}.items()]
            + [f"{n:10s} cache folders: old {OLD_LOCATIONS[n]}, new {new_folders[n]}" for n in per_ds],
            "out": [
                f"{n:10s} frames {tuple(v['off'].shape)}; planted stale frames served: {v['stale_read']}; "
                f"cache off == on == on again: "
                f"{bool(torch.equal(v['off'], v['on']) and torch.equal(v['off'], v['again']))}"
                for n, v in per_ds.items()
            ],
        },
        {
            "same settings twice: same cache location": first == second,
            "each setting changed in turn (split, T, binning, resolution, denoise, version): "
            "a different location each time": all_distinct,
            "old T-only location present on disk: not read (new folder built, planted frames not served)": all(
                not v["stale_read"] and new_folders[n] for n, v in per_ds.items()
            ),
            "cache on vs cache off, same sample: identical frames (first build and re-read), "
            "all four loaders": all(
                torch.equal(v["off"], v["on"]) and torch.equal(v["off"], v["again"])
                for v in per_ds.values()
            ),
        },
    )
