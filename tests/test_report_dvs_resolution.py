"""Report for DS3: DVSGesture frames are 32x32, DVS-CIFAR10 48x48, NMNIST stays 34x34; the native
size and any other size stay available through the dataset YAML. CPU only, synthetic 128x128 events,
no download, a few seconds.

Run with ``make test-dvs-resolution``.

Seam: the two DVS loaders (each run with its tonic class replaced by a synthetic 128x128 one), the
shared ``datasets.event_frames`` transform, ``datasets.event_cache.cache_location``, and the four
networks (FC, RC, Conv, VGG9) built from the shipped model configs.
"""

import importlib
import inspect
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

T = 3
NATIVE = (128, 128, 2)
DT = np.dtype([("x", "<i4"), ("y", "<i4"), ("t", "<i4"), ("p", "<i4")])
LOADERS = {
    "dvsgesture": ("datasets.dvsgesture_loader", "DVSGesture", "DVSGestureLoader"),
    "dvscifar10": ("datasets.dvscifar10_loader", "CIFAR10DVS", "DVSCifar10Loader"),
}
# dataset key in the model YAMLs, and the shape the loader delivers by default
SHAPES = {"dvsgesture": (2, 32, 32), "dvscifar10": (2, 48, 48)}


def _events(i):
    from tonic.io import make_structured_array

    rng = np.random.default_rng(i)
    n = 300
    t = np.sort(rng.integers(0, 90_000, n))
    return make_structured_array(rng.integers(0, 128, n), rng.integers(0, 128, n), t, rng.integers(0, 2, n), dtype=DT)


def _fake_class():
    class Fake:
        sensor_size = NATIVE

        def __init__(self, save_to=None, train=True, transform=None):
            self.transform = transform
            self.data = [f"r{i}" for i in range(10)]
            self.targets = [i % 3 for i in range(10)]  # the loaders read the classes to split off validation

        def __len__(self):
            return 10

        def __getitem__(self, i):
            ev = _events(i)
            return (self.transform(ev) if self.transform else ev), i % 3

    return Fake


def _batch(monkeypatch, name, root, **kw):
    module, attr, fn = LOADERS[name]
    with monkeypatch.context() as mp:
        mod = importlib.import_module(module)
        mp.setattr(mod, attr, _fake_class())
        if name == "dvscifar10":  # the split (DS4) is not under test here: 7 train / 1 val / 2 test
            mp.setattr(mod, "read_split_file", lambda: None)
            mp.setattr(mod, "split_indices", lambda data, split: (list(range(7)), [7], [8, 9]))
        _, _, test = getattr(mod, fn)(
            batch_size=2, T=T, num_workers=0, seed=0, data_root=str(root), use_cache=False, **kw
        )
        return next(iter(test))[0]


def _forward(net_name, dataset, batch):
    """Build the network from its shipped config for this dataset; run one time step of the batch."""
    from networks import NETWORK_REGISTRY

    cfg = yaml.safe_load((_ROOT / "config" / "default" / "models" / f"{net_name}.yaml").read_text())
    section = {**cfg.get("default", {}), **cfg[dataset]}
    ok = inspect.signature(NETWORK_REGISTRY[net_name]).parameters
    args = {k: (v["value"] if isinstance(v, dict) else v) for k, v in section.items() if k in ok}
    net = NETWORK_REGISTRY[net_name](**args)
    out = net(batch[0])
    while isinstance(out, (tuple, list)):  # (spikes, membranes), each maybe a per-layer list: take the output layer
        out = out[0] if isinstance(out[0], (tuple, list)) or not isinstance(out[0], torch.Tensor) else out[0]
        out = out[-1] if isinstance(out, (tuple, list)) else out
    return tuple(out.shape)


def test_dvs_resolution_report(monkeypatch, tmp_path):
    """Default sizes, native option, equal totals, networks build, resolution in the cache location.
    Why it matters: 128x128 frames made every DVS run far more expensive than needed (D6).
    """
    from datasets.event_cache import cache_location
    from datasets.event_frames import cache_settings, frame_transform
    from tonic import transforms as tt

    seed(0)
    asked = "make test-dvs-resolution\npytest tests/test_report_dvs_resolution.py -s"

    gesture = _batch(monkeypatch, "dvsgesture", tmp_path / "g")
    cifar = _batch(monkeypatch, "dvscifar10", tmp_path / "c")
    native = _batch(monkeypatch, "dvsgesture", tmp_path / "n", resolution=128)
    other = _batch(monkeypatch, "dvscifar10", tmp_path / "o", resolution=[64, 64])

    ev = _events(0)
    kept = len(tt.Denoise(filter_time=10000)(ev))
    coarse = frame_transform(NATIVE, T, resolution=(32, 32))(ev)

    forwards = {}
    for dataset, batch in (("dvsgesture", gesture), ("dvscifar10", cifar)):
        for net in ("fc_snn", "r_snn", "conv_snn", "vgg9"):
            forwards[f"{net} on {dataset} {tuple(batch.shape[2:])}"] = _forward(net, dataset, batch)

    loc32 = cache_location(tmp_path, "train", **cache_settings(T, (32, 32), 10000))
    loc48 = cache_location(tmp_path, "train", **cache_settings(T, (48, 48), 10000))

    show(
        "DVS resolution",
        asked,
        {
            "in": [f"synthetic 300-event streams on a {NATIVE[:2]} sensor, T={T}"],
            "through": [
                f"DVSGesture default batch {tuple(gesture.shape)}",
                f"DVS-CIFAR10 default batch {tuple(cifar.shape)}",
                f"DVSGesture resolution=128 batch {tuple(native.shape)}; DVS-CIFAR10 resolution=[64,64] batch {tuple(other.shape)}",
                f"events kept by denoise {kept}; frame total at 32x32 {coarse.sum().item():.0f}",
                f"cache folders: {loc32.name} | {loc48.name}",
            ],
            "out": [f"{k}: output {v}" for k, v in forwards.items()],
        },
        {
            "DVSGesture default -> frames [T, 2, 32, 32]": tuple(gesture.shape[:1] + gesture.shape[2:]) == (T, 2, 32, 32),
            "DVS-CIFAR10 default -> frames [T, 2, 48, 48]": tuple(cifar.shape[:1] + cifar.shape[2:]) == (T, 2, 48, 48),
            "native option -> frames [T, 2, 128, 128]": tuple(native.shape[:1] + native.shape[2:]) == (T, 2, 128, 128),
            "another size is available (64x64)": tuple(other.shape[2:]) == (2, 64, 64),
            "total count before vs after downsampling -> equal": coarse.sum().item() == kept,
            "FC, RC, Conv, VGG9 built on each new shape -> one forward pass runs": len(forwards) == 8,
            "two resolutions -> different cache locations": loc32 != loc48,
        },
    )
