"""Report: train / validation / test are disjoint, the validation split is fixed, and an HPO
trial selects and prunes on validation only. CPU only, no download, a few seconds.

Run with ``make test-validation-split``.

Seams:
- the split: ``MNISTLoader`` on a tiny MNIST written to a temp folder (raw idx files, 200 train and
  56 test images, unequal class sizes). Image ``i`` is a constant grey level ``i``, so the sample id
  is read back from any pixel of the loaded batches; direct coding keeps it exact.
- the HPO behaviour: ``experiment._train_and_evaluate`` with a ``FakeTrial``, and ``experiment.main``
  with a one-trial Optuna study, both on the synthetic loader. ``experiment.evaluate`` is replaced by a
  recorder that returns scripted accuracies, so the test knows which loader each call received.
"""

import logging
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# class sizes of the 200 train images (unequal on purpose: stratified is not "same count per class")
TRAIN_CLASS_SIZES = [40, 30, 25, 20, 20, 15, 15, 15, 10, 10]
N_TEST = 56  # ids 200..255
VAL_FRACTION = 0.1
VAL_SCRIPT = [0.2, 0.6, 0.4]  # validation accuracy the recorder returns, epoch by epoch
TEST_VALUE = 0.99  # what a (forbidden) test call would return


def _write_idx(raw: Path, prefix: str, ids, labels):
    raw.mkdir(parents=True, exist_ok=True)
    imgs = np.stack([np.full((28, 28), i, dtype=np.uint8) for i in ids])
    (raw / f"{prefix}-images-idx3-ubyte").write_bytes(
        struct.pack(">IIII", 2051, len(ids), 28, 28) + imgs.tobytes()
    )
    (raw / f"{prefix}-labels-idx1-ubyte").write_bytes(
        struct.pack(">II", 2049, len(ids)) + np.asarray(labels, dtype=np.uint8).tobytes()
    )


def _fake_mnist(root: Path):
    """Returns (train labels by id, test labels by id)."""
    train_labels = [c for c, n in enumerate(TRAIN_CLASS_SIZES) for _ in range(n)]
    rng = np.random.default_rng(0)
    rng.shuffle(train_labels)  # ids are not sorted by class
    test_labels = [i % 10 for i in range(N_TEST)]
    raw = root / "MNIST" / "raw"
    _write_idx(raw, "train", range(200), train_labels)
    _write_idx(raw, "t10k", range(200, 200 + N_TEST), test_labels)
    return train_labels, test_labels


def _ids(loader) -> list[int]:
    """Sample ids of every sample of a loader (grey level read back from the centre pixel)."""
    out = []
    for x, _ in loader:
        grey = (x[0, :, 0, 14, 14] * 0.3081 + 0.1307) * 255
        out += [int(round(g.item())) for g in grey]
    return out


def _mnist(root, seed_):
    from datasets.mnist_loader import MNISTLoader

    return MNISTLoader(
        batch_size=16, T=2, num_workers=0, seed=seed_, data_root=str(root), download=False,
        direct_coding=True, val_fraction=VAL_FRACTION,
    )


# ── HPO side ─────────────────────────────────────────────────────────────────


class _Recorder:
    """Stands in for ``experiment.evaluate``: scripted validation accuracy, 0.99 for test."""

    def __init__(self, test_loader):
        self.test_loader = test_loader
        self.val_calls = 0
        self.test_calls = 0

    def __call__(self, network, loader, device, progress=False):
        if loader is self.test_loader:
            self.test_calls += 1
            acc = TEST_VALUE
        else:
            acc = VAL_SCRIPT[self.val_calls % len(VAL_SCRIPT)]
            self.val_calls += 1
        return {"accuracy": acc, "time_s": 0.0, "peak_memory_mb": None}


def _spec(dataset, name, opt=False):
    from campaign.experiment_spec import ExperimentSpec

    trainer = {"name": "bptt", "lr": 1e-3}
    if opt:
        trainer["lr"] = {"value": 1e-3, "type": "float", "min": 1e-4, "max": 1e-2, "log": True}
    return ExperimentSpec(
        name=name,
        opt=opt,
        trainer=trainer,
        model={"name": "fc_snn", "in_shape": (20,), "num_classes": 4, "hidden_sizes": [8]},
        dataset={"name": dataset, "T": 5},
        runtime={"epochs": len(VAL_SCRIPT), "device": "cpu", "seed": 0, "batch_size": 4, "metrics": True},
        optuna={"n_trials": 1, "direction": "maximize", "sampler": "random"} if opt else {},
    )


def _install(monkeypatch, holder: list):
    """Registry entry "synthetic": builds the loaders and puts a fresh recorder on ``experiment.evaluate``."""
    import experiment
    from datasets import LOADER_REGISTRY
    from helpers import synthetic_loader

    inner = synthetic_loader()

    def factory(**kw):
        triple = inner(**kw)
        rec = _Recorder(triple[2])
        holder.append(rec)
        monkeypatch.setattr(experiment, "evaluate", rec)
        return triple

    monkeypatch.setitem(LOADER_REGISTRY, "synthetic", factory)


def test_validation_split_report(monkeypatch, tmp_path):
    import experiment
    from helpers import FakeTrial

    seed(0)
    asked = "make test-validation-split\npytest tests/test_report_validation_split.py -s"

    # 1. the split, through the real MNIST loader, for two run seeds
    root = tmp_path / "data"
    train_labels, _ = _fake_mnist(root)
    tr42, va42, te42 = _mnist(root, 42)
    tr43, va43, te43 = _mnist(root, 43)
    ids_tr, ids_va, ids_te = _ids(tr42), _ids(va42), _ids(te42)
    ids_va43, ids_tr43 = _ids(va43), _ids(tr43)
    val_counts = Counter(train_labels[i] for i in ids_va)
    off = {c: abs(val_counts.get(c, 0) - VAL_FRACTION * n) for c, n in enumerate(TRAIN_CLASS_SIZES)}

    # 2. one HPO trial (FakeTrial) with scripted validation accuracies
    recs: list = []
    _install(monkeypatch, recs)
    trial = FakeTrial()
    out = tmp_path / "trial"
    out.mkdir()
    experiment._train_and_evaluate(_spec("synthetic", "trial"), out, logging.getLogger("validation_split"), trial=trial)
    rec = recs[-1]
    reported = [v for _, v in trial.reports]
    steps = [s for s, _ in trial.reports]

    # 3. the study objective, through experiment.main with one real Optuna trial
    opt_out = tmp_path / "opt"
    opt_out.mkdir()
    spec_path = tmp_path / "opt_spec.json"
    spec_path.write_text(_spec("synthetic", "opt_demo", opt=True).to_json())
    _install(monkeypatch, recs)
    root_logger = logging.getLogger()
    saved_handlers, saved_level = list(root_logger.handlers), root_logger.level
    try:
        experiment.main(str(spec_path), str(opt_out))
    finally:
        for h in list(root_logger.handlers):
            root_logger.removeHandler(h)
        for h in saved_handlers:
            root_logger.addHandler(h)
        root_logger.setLevel(saved_level)
    rec2 = recs[-1]
    best = yaml.safe_load((opt_out / "optuna" / "best_params.yaml").read_text())

    sets = [set(ids_tr), set(ids_va), set(ids_te)]
    show(
        "validation split",
        asked,
        {
            "in": [
                f"fake MNIST: {len(train_labels)} train, {N_TEST} test, class sizes {TRAIN_CLASS_SIZES}",
                f"val_fraction {VAL_FRACTION}, run seeds 42 and 43",
            ],
            "through": [
                f"train {len(ids_tr)}   validation {len(ids_va)}   test {len(ids_te)}",
                f"validation class counts  {dict(sorted(val_counts.items()))}",
                f"expected (10 percent)    {dict(enumerate(v * VAL_FRACTION for v in TRAIN_CLASS_SIZES))}",
            ],
            "out": [
                f"validation ids, seed 42  {sorted(ids_va)[:8]} ...",
                f"validation ids, seed 43  {sorted(ids_va43)[:8]} ...",
                f"trial: epochs {len(reported)}, evaluate on validation {rec.val_calls}, on test {rec.test_calls}",
                f"values reported to the pruner  {reported} (steps {steps})",
                f"study objective (trials.csv / best_params.yaml)  {best['value']}",
            ],
            "numbers": [f"evaluate on test during the one-trial study: {rec2.test_calls}"],
        },
        {
            "train / validation / test sample ids: disjoint, train + validation = the 200 train images": (
                not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
                and sorted(ids_tr + ids_va) == list(range(200))
                and len(ids_va) > 0
            ),
            "validation class counts: stratified (within one sample of 10 percent of each class)": (
                set(val_counts) == set(range(10)) and max(off.values()) <= 1
            ),
            "validation ids for seeds 42 and 43: identical": (
                sorted(ids_va) == sorted(ids_va43) and sorted(ids_tr) == sorted(ids_tr43)
            ),
            "one HPO trial: calls to evaluate on test: 0": (
                rec.test_calls == 0 and rec2.test_calls == 0 and rec.val_calls == len(VAL_SCRIPT)
            ),
            "values reported to the pruner: validation accuracy, one per epoch": (
                reported == VAL_SCRIPT and steps == [1, 2, 3]
            ),
            "trial objective: best validation accuracy": abs(best["value"] - max(VAL_SCRIPT)) < 1e-9,
        },
    )
