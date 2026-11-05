"""Regression for the SHD loader on tonic 1.6.0: ``_SHDFixed`` builds on real tonic code.

Run with ``make test-shd-targets``. CPU only, no download (a tiny HDF5 file stands in for SHD).
tonic's ``Dataset.__init__`` assigns ``self.targets = []``; the loader's read-only ``targets``
property made that raise ``AttributeError`` (found when the image first loaded SHD on Legion).
"""

import h5py
import numpy as np

from datasets.shd_loader import _SHDFixed


def _fake_shd(root, labels):
    folder = root / "_SHDFixed"
    folder.mkdir(parents=True)
    with h5py.File(folder / "shd_train.h5", "w") as f:
        f["labels"] = np.asarray(labels)
        f["extra/keys"] = np.arange(20)
        f["extra/speaker"] = np.zeros(len(labels), dtype=int)


def test_shd_fixed_instantiates_and_reads_targets(tmp_path, monkeypatch):
    labels = [3, 1, 4, 1, 5]
    _fake_shd(tmp_path, labels)
    monkeypatch.setattr(_SHDFixed, "_check_exists", lambda self: True)
    ds = _SHDFixed(save_to=str(tmp_path), train=True)
    assert ds.targets == labels
