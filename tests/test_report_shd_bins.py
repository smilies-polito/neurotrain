"""Report for DS2b: SHD frames are raw spike counts in fixed 10 ms bins over 1 s (T = 100).
CPU only, synthetic spike trains, no download, a few seconds.

Run with ``make test-shd-bins``.

Seam: ``SHDLoader`` with its tonic dataset class (``_SHDFixed``) replaced by a tiny synthetic one that
returns hand-written spike trains (times in seconds, channel). Frames are read through the loader's
test DataLoader, shape [T, B, 700] with batch size 1.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

# name -> list of (time in seconds, channel); the last spike sets the recording length
SAMPLES = {
    "half": [(0.005, 7), (0.495, 9)],  # 0.5 s recording
    "long": [(0.995, 5), (1.05, 5), (1.19, 6)],  # 1.2 s recording; two spikes after 1 s
    "double": [(0.123, 3), (0.127, 3), (0.9, 1)],  # two spikes, one channel, one bin
    "quarter_half": [(0.25, 11), (0.49, 2)],  # 0.5 s recording
    "quarter_full": [(0.25, 11), (0.99, 2)],  # 1.0 s recording
}
NAMES = list(SAMPLES)


def _fake_shd():
    from tonic.io import make_structured_array

    class Fake:
        sensor_size = (700, 1, 1)

        def __init__(self, save_to=None, train=True, transform=None):
            self.transform = transform
            self.targets = [0] * len(NAMES)  # the loader reads the classes to split off validation

        def __len__(self):
            return len(NAMES)

        def __getitem__(self, i):
            spikes = SAMPLES[NAMES[i]]
            dt = np.dtype([("x", "<i4"), ("t", "<i4"), ("p", "<i4")])
            t = np.array([round(s * 1e6) for s, _ in spikes])
            x = np.array([c for _, c in spikes])
            ev = make_structured_array(x, t, np.ones(len(t), dtype=int), dtype=dt)
            return (self.transform(ev) if self.transform else ev), 0

    return Fake


def _frames(mod, root, T=100, **kw):
    _, _, test = mod.SHDLoader(
        batch_size=1, T=T, num_workers=0, seed=0, data_root=str(root), use_cache=False, **kw
    )
    return torch.cat([x for x, _ in test], dim=1)  # [T, N, 700]


def test_shd_bins_report(monkeypatch, tmp_path):
    """Fixed 10 ms bins, raw counts, crop/pad at the end, mismatched T refused.
    Why it matters: stretching each utterance to 100 bins and clipping erased absolute timing (D3, D5).
    """
    import datasets.shd_loader as mod

    seed(0)
    monkeypatch.setattr(mod, "_SHDFixed", _fake_shd())
    asked = "make test-shd-bins\npytest tests/test_report_shd_bins.py -s"

    x = _frames(mod, tmp_path)
    f = {n: x[:, i, :] for i, n in enumerate(NAMES)}  # name -> [100, 700]

    def active_bins(n):
        return sorted(set(torch.nonzero(f[n].sum(1)).flatten().tolist()))

    def refused(**kw):
        try:
            _frames(mod, tmp_path, **kw)
        except ValueError as e:
            return str(e)
        return None

    err_T = refused(T=50)
    err_bw = refused(T=100, bin_width=0.02)
    ok_bw = _frames(mod, tmp_path, T=50, bin_width=0.02)

    # cache folders on disk, one per (bin width, duration)
    for key, kw in {"10ms": dict(T=100), "20ms": dict(T=50, bin_width=0.02), "2s": dict(T=200, duration=2.0)}.items():
        # tonic's DiskCachedDataset creates the folder when the first sample is read
        _, _, test = mod.SHDLoader(
            batch_size=1, num_workers=0, data_root=str(tmp_path / key), use_cache=True, **kw
        )
        next(iter(test))
    folders = {
        k: sorted(p.name for p in (tmp_path / k / "SHD" / "cache").iterdir()) for k in ("10ms", "20ms", "2s")
    }
    all_folders = [n for v in folders.values() for n in v if n.startswith("test_")]

    show(
        "shd bins",
        asked,
        {
            "in": [f"{n}: spikes (s, channel) {SAMPLES[n]}" for n in NAMES],
            "through": [f"{n}: frame {tuple(f[n].shape)}, active bins {active_bins(n)}" for n in NAMES],
            "out": [
                f"T=50 with 10 ms bins over 1 s: {err_T}",
                f"T=100 with 20 ms bins over 1 s: {err_bw}",
                f"T=50 with 20 ms bins: frame {tuple(ok_bw.shape)}",
                *[f"cache folders ({k}): {v}" for k, v in folders.items()],
            ],
        },
        {
            "0.5 s sample: 100 bins of 10 ms, the last 50 empty": f["half"].shape == (100, 700)
            and active_bins("half") == [0, 49]
            and f["half"][50:].sum() == 0,
            "1.2 s sample: 100 bins of 10 ms, spikes after 1 s dropped": f["long"].shape == (100, 700)
            and active_bins("long") == [99]
            and f["long"].sum() == 1,
            "two spikes on one channel in one bin: that cell holds 2": f["double"][12, 3].item() == 2.0,
            "a spike at 0.25 s in samples of 0.5 s and 1.0 s: same bin in both": active_bins("quarter_half")[0]
            == active_bins("quarter_full")[0]
            == 25
            and f["quarter_half"][25, 11] == f["quarter_full"][25, 11] == 1.0,
            "T not equal to duration / bin width: fails with a clear error": err_T is not None
            and "T=50" in err_T
            and "bin_width" in err_T
            and "duration" in err_T
            and err_bw is not None
            and ok_bw.shape[0] == 50,
            "bin width and duration are part of the cache location": len(all_folders) == len(set(all_folders)) == 3,
        },
    )
