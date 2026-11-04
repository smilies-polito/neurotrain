"""Report for DS2a: DVSGesture, DVS-CIFAR10 and NMNIST frames hold raw event counts, no clipping.
CPU only, synthetic events, no download, a few seconds.

Run with ``make test-event-counts``.

Seam: ``datasets.event_frames`` (the shared denoise-then-frame transform and its cache settings) and the
three event loaders, each run with its tonic dataset class replaced by a tiny synthetic one.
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
SENSOR = (8, 8, 2)
DT = np.dtype([("x", "<i4"), ("y", "<i4"), ("t", "<i4"), ("p", "<i4")])
LOADERS = {
    "dvsgesture": ("datasets.dvsgesture_loader", "DVSGesture", "DVSGestureLoader"),
    "dvscifar10": ("datasets.dvscifar10_loader", "CIFAR10DVS", "DVSCifar10Loader"),
    "nmnist": ("datasets.nmnist_loader", "NMNIST", "NMNISTLoader"),
}


def _ev(rows):
    from tonic.io import make_structured_array

    a = np.array(rows).T
    return make_structured_array(a[0], a[1], a[2], a[3], dtype=DT)


def _fake_class():
    class Fake:
        sensor_size = SENSOR

        def __init__(self, save_to=None, train=True, transform=None):
            self.transform = transform
            self.data = [f"cls/r{i}.aedat4" for i in range(10)]  # DVS-CIFAR10 reads its recording list
            self.targets = [i % 3 for i in range(10)]  # the loaders read the classes to split off validation

        def __len__(self):
            return 10

        def __getitem__(self, i):
            # many events on one pixel column, so counts above 1 are certain
            ev = _ev([(i % 8, 3, 1000 * k, k % 2) for k in range(100)])
            return (self.transform(ev) if self.transform else ev), i % 3

    return Fake


def _first_batch(loader_fn, root):
    # the fake sensors are tiny: keep their own size (DS3's DVS defaults would be an upscale)
    extra = {"resolution": None} if "resolution" in inspect.signature(loader_fn).parameters else {}
    _, _, test = loader_fn(batch_size=2, T=T, num_workers=0, seed=0, data_root=str(root), use_cache=False, **extra)
    return next(iter(test))[0]


def test_event_counts_report(monkeypatch, tmp_path):
    """Repeated events add up, totals survive denoise, T frames by default, fixed delta on request,
    unknown binning refused, counts and fixed delta never share a cache folder.
    Why it matters: clipping to 0/1 turned frames into silhouettes (report D2, D3, D4).
    """
    from datasets.event_frames import frame_transform, cache_settings
    from datasets.event_cache import cache_location
    from tonic import transforms as tt

    seed(0)
    asked = "make test-event-counts\npytest tests/test_report_event_counts.py -s"

    # 1. three events at one pixel, one polarity, inside one bin (T=2 over 0..100 us); no denoise
    three = _ev([(2, 5, 10, 1), (2, 5, 20, 1), (2, 5, 30, 1), (0, 0, 100, 0)])
    f3 = frame_transform(SENSOR, T=2, denoise=None)(three)
    cell = f3[0, 1, 5, 2].item()

    # 2. total of a stack vs the events kept by denoise (reference: tonic's own Denoise)
    rng = np.random.default_rng(0)
    n = 400
    rows = sorted(
        zip(rng.integers(0, 8, n), rng.integers(0, 8, n), rng.integers(0, 200_000, n), rng.integers(0, 2, n)),
        key=lambda r: r[2],
    )
    big = _ev(rows)
    kept = len(tt.Denoise(filter_time=10000)(big))
    stack = frame_transform(SENSOR, T=T)(big)
    total = stack.sum().item()

    # 3. default binning, fixed delta, unknown
    default_shape = tuple(stack.shape)
    fixed = frame_transform(SENSOR, T=T, binning="time_window", time_window=50_000, denoise=None)(big)
    expected_bins = int(np.ceil((big["t"].max() - big["t"].min() + 1) / 50_000))
    try:
        frame_transform(SENSOR, T=T, binning="bogus")
        err = ""
    except ValueError as e:
        err = str(e)

    # 4. cache locations
    loc_counts = cache_location(tmp_path, "train", **cache_settings(T, (8, 8), 10000))
    loc_fixed = cache_location(
        tmp_path, "train", **cache_settings(T, (8, 8), 10000, binning="time_window", time_window=50_000)
    )

    # 5. the three real loaders, counts not clipped
    per = {}
    for name, (module, attr, fn) in LOADERS.items():
        with monkeypatch.context() as mp:
            mod = importlib.import_module(module)
            mp.setattr(mod, attr, _fake_class())
            if name == "dvscifar10":  # tiny split file: 8 train, 1 val, 1 test (DS4 reads the split from a file)
                tiny = tmp_path / "tiny_split.txt"
                tiny.write_text("".join(f"{'train' if i < 8 else 'val' if i == 8 else 'test'} cls/r{i}.aedat4\n" for i in range(10)))
                mp.setattr(mod, "SPLIT_FILE", tiny)
            x = _first_batch(getattr(mod, fn), tmp_path / name)
            per[name] = (tuple(x.shape), x.max().item())

    show(
        "event counts",
        asked,
        {
            "in": [
                f"three events at pixel (x=2,y=5), polarity 1, one bin; {len(big)}-event stream, sensor {SENSOR}",
                f"loaders on fake streams: {', '.join(LOADERS)}",
            ],
            "through": [
                f"cell holding the three events: {cell}",
                f"events kept by denoise {kept}; frame stack total {total}",
                f"default frames {default_shape}; fixed 50 ms frames {tuple(fixed.shape)} (expected {expected_bins} bins)",
                f"unknown binning error: {err}",
                f"counts folder: {loc_counts.name}",
                f"fixed-delta folder: {loc_fixed.name}",
            ],
            "out": [f"{k}: batch {s}, max cell {m}" for k, (s, m) in per.items()],
        },
        {
            "three events at one pixel in one bin -> that cell holds 3": cell == 3,
            "total of a frame stack equals the number of events kept after denoise": total == kept,
            "default binning: T frames per sample, as today": default_shape[0] == T
            and all(s[0] == T for s, _ in per.values()),
            "fixed-delta option: bins of the configured duration": fixed.shape[0] == expected_bins
            and fixed.sum().item() == len(big),
            "unknown binning value fails with a clear error": "bogus" in err,
            "counts vs fixed delta: different cache locations": loc_counts != loc_fixed,
            "loaders (DVSGesture, DVS-CIFAR10, NMNIST): counts above 1 reach the batch": all(
                m > 1 for _, m in per.values()
            ),
        },
    )
