"""Report for DS4: the DVS-CIFAR10 test set is the same for every run seed and every machine.
CPU only, a fake folder of empty recordings, no download, a few seconds.

Run with ``make test-dvscifar10-split``.

Seam: ``DVSCifar10Loader`` with its tonic class (``CIFAR10DVS``) replaced by a fake that lists the
recordings of a folder in a chosen order and makes events from each recording's name. The committed
split file (``src/datasets/splits/dvscifar10_split.txt``) is read directly for the counts.
"""

import os
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import datasets.dvscifar10_loader as mod  # noqa: E402

SPLIT_FILE = Path(mod.SPLIT_FILE)
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()


def _read_split():
    rows = [l.split() for l in SPLIT_FILE.read_text().splitlines() if l and not l.startswith("#")]
    return {s: [n for k, n in rows if k == s] for s in ("train", "val", "test")}


def _make_folder(root: Path, names):
    for n in names:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def _fake_class(order):
    """order: "sorted" or "shuffled" (the order the fake lists recordings in, as os.walk may)."""

    class Fake:
        sensor_size = (16, 16, 2)
        classes = {c: i for i, c in enumerate(CLASSES)}

        def __init__(self, save_to, transform=None):
            self.transform = transform
            self.data = sorted(
                os.path.join(d, f) for d, _, fs in os.walk(save_to) for f in fs if f.endswith(".aedat4")
            )
            if order == "shuffled":
                np.random.default_rng(5).shuffle(self.data)
            self.targets = [self.classes[Path(p).parent.name] for p in self.data]

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            from tonic.io import make_structured_array

            rng = np.random.default_rng(zlib.crc32(Path(self.data[i]).name.encode()) + self.targets[i])
            n = 50
            dt = np.dtype([("x", "<i4"), ("y", "<i4"), ("t", "<i4"), ("p", "<i4")])
            ev = make_structured_array(
                rng.integers(0, 16, n), rng.integers(0, 16, n),
                np.sort(rng.integers(0, 100_000, n)), rng.integers(0, 2, n), dtype=dt,
            )
            return (self.transform(ev) if self.transform else ev), self.targets[i]

    return Fake


def _loaders(monkeypatch, root, order="sorted", seed_=42, **kw):
    monkeypatch.setattr(mod, "CIFAR10DVS", _fake_class(order))
    # the fake sensor is tiny: keep its own size (DS3's 48x48 default would be an upscale)
    return mod.DVSCifar10Loader(
        batch_size=100, T=3, num_workers=0, seed=seed_, data_root=str(root), use_cache=False,
        **{"resolution": None, **kw},
    )


def _test_set(loader):
    xs, ys = zip(*list(loader))
    return torch.cat(xs, dim=1), torch.cat(ys)


def _fails(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return str(e)
    return None


def test_dvscifar10_split_report(monkeypatch, tmp_path):
    """Committed split file: 8100/900/1000, 100 test per class. Test set unchanged for seeds 42 and 43 and for
    shuffled file order; a missing or extra recording fails naming it; `train_fraction` is refused.
    Why it matters: the reported test accuracy must be on the same recordings in every run (DS4, D7-D9).
    """
    seed(0)
    asked = "make test-dvscifar10-split\npytest tests/test_report_dvscifar10_split.py -s"

    # 1. the committed file
    split = _read_split()
    tr, va, te = split["train"], split["val"], split["test"]
    per_class = Counter(n.split("/")[0] for n in te)
    def _idx(n):
        return int(n.rsplit("_", 1)[1].split(".")[0])

    # natural (numeric) order per class: train is exactly indices 0-899, test exactly 900-999
    first_ok = all(
        sorted((n for n in tr + va + te if n.startswith(c + "/")), key=_idx)[:900]
        == sorted((n for n in tr + va if n.startswith(c + "/")), key=_idx)
        for c in CLASSES
    )
    test_idx_ok = all(
        sorted(_idx(n) for n in te if n.startswith(c + "/")) == list(range(900, 1000)) for c in CLASSES
    )
    train_idx_ok = all(
        sorted(_idx(n) for n in tr if n.startswith(c + "/")) == list(range(810)) for c in CLASSES
    ) and all(  # FW3: the validation recordings are indices 810-899 of every class
        sorted(_idx(n) for n in va if n.startswith(c + "/")) == list(range(810, 900)) for c in CLASSES
    )

    # 2. a fake folder with every listed recording, empty
    root = tmp_path / "data"
    _make_folder(root / "DVSCIFAR10", tr + va + te)
    train42, val42, test42 = _loaders(monkeypatch, root, seed_=42)
    x42, y42 = _test_set(test42)
    _, _, test43 = _loaders(monkeypatch, root, seed_=43)
    x43, y43 = _test_set(test43)
    _, _, test_sh = _loaders(monkeypatch, root, order="shuffled", seed_=42)
    xsh, ysh = _test_set(test_sh)
    n_train_loader, n_val_loader = len(train42.dataset), len(val42.dataset)

    # 3. one recording missing, one extra
    gone = root / "DVSCIFAR10" / te[0]
    gone.unlink()
    missing_msg = _fails(lambda: _loaders(monkeypatch, root))
    gone.touch()
    extra = root / "DVSCIFAR10" / "cat" / "cifar10_cat_5000.aedat4"
    extra.touch()
    extra_msg = _fails(lambda: _loaders(monkeypatch, root))
    extra.unlink()

    # 4. the removed key
    try:
        _loaders(monkeypatch, root, train_fraction=0.8)
        key_msg = None
    except TypeError as e:
        key_msg = str(e)
    import yaml

    yaml_cfg = yaml.safe_load((_ROOT / "config/default/datasets/dvscifar10.yaml").read_text())

    show(
        "dvscifar10 split",
        asked,
        {
            "in": [f"{SPLIT_FILE.name}: {len(tr)} train, {len(va)} val, {len(te)} test lines; fake folder of empty recordings"],
            "through": [
                f"test recordings per class: {dict(per_class)}",
                f"loader train {n_train_loader}, val {n_val_loader}, test {len(y42)}",
                f"missing: {missing_msg}",
                f"extra: {extra_msg}",
                f"train_fraction: {key_msg}",
            ],
            "out": [f"test frames {tuple(x42.shape)}"],
        },
        {
            "split file: 8100 train, 900 val, 1000 test, 100 test per class, no overlap": (
                len(tr) == 8100 and len(va) == 900 and len(te) == 1000 and set(per_class.values()) == {100}
                and len(per_class) == 10 and not set(tr) & set(te) and not set(tr) & set(va)
                and not set(va) & set(te) and first_ok
            ),
            "test set per class is exactly indices 900-999, val 810-899, train 0-809 (numeric order, not string order)": (
                test_idx_ok and train_idx_ok
            ),
            "loader built from the file: 8100 train, 900 val, 1000 test": (
                n_train_loader == 8100 and n_val_loader == 900 and len(y42) == 1000
            ),
            "run seeds 42 and 43: identical test set": torch.equal(x42, x43) and torch.equal(y42, y43),
            "fake folder listed in shuffled order: identical test set": torch.equal(x42, xsh)
            and torch.equal(y42, ysh),
            "one recording missing on disk: fails, naming the recording": bool(missing_msg)
            and te[0] in missing_msg,
            "one recording on disk but not listed: fails, naming the recording": bool(extra_msg)
            and "cifar10_cat_5000" in extra_msg,
            "config with train_fraction: fails as an unknown key": bool(key_msg)
            and "train_fraction" in key_msg and "train_fraction" not in yaml_cfg,
        },
    )
