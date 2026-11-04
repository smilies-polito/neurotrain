"""Report for FW10 (D21): a final run takes N seeds of the selected config, one output folder per seed,
and a summary with mean +- std. CPU only, no download, a few seconds.

Run with ``make test-seed-loop``.

Seam: ``experiment._main`` on a non-HPO spec with ``runtime.n_seeds = 3`` (BPTT, FC, 2 epochs), read
back through the ``metrics.json`` of each seed folder and ``summary.json``. The data is the real
``MNISTLoader`` on a tiny MNIST written to a temp folder; a wrapper around the registry entry records
the ``seed`` each run passed and the validation / test sample ids it received.
"""

import json
import logging
import statistics
import sys
from pathlib import Path

from rich.table import Table

from show import seed, show
from test_report_validation_split import _fake_mnist, _ids, _mnist

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

N_SEEDS = 3
FIELDS = ("test_accuracy", "val_accuracy", "train_loss")


def _spec(root):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name="fw10",
        opt=False,
        trainer={"name": "bptt", "lr": 1e-2},
        model={"name": "fc_snn", "in_shape": [1, 28, 28], "num_classes": 10, "hidden_sizes": [8]},
        dataset={"name": "mnist", "T": 2, "num_workers": 0, "data_root": str(root), "download": False,
                 "direct_coding": True, "val_fraction": 0.1},
        runtime={"epochs": 2, "device": "cpu", "batch_size": 16, "neurobench": False,
                 "n_seeds": N_SEEDS},
    )


def test_seed_loop_report(tmp_path, monkeypatch):
    import experiment
    from datasets import LOADER_REGISTRY

    seed(0)
    root = tmp_path / "data"
    _fake_mnist(root)
    real = LOADER_REGISTRY["mnist"]
    seen = []  # (seed, validation ids, test ids) per loader built

    def spy(**kw):
        train, val, test = real(**kw)
        seen.append((kw.get("seed"), _ids(val), _ids(test)))
        return train, val, test

    monkeypatch.setitem(LOADER_REGISTRY, "mnist", spy)
    out = tmp_path / "final"
    out.mkdir()
    experiment._main(_spec(root), out)

    folders = sorted(p.name for p in out.iterdir() if p.is_dir())
    runs = [json.loads((out / f / "metrics.json").read_text()) for f in folders]
    summary = json.loads((out / "summary.json").read_text())

    t = Table("folder", "seed", "val acc", "test acc")
    for f, m in zip(folders, runs):
        t.add_row(f, str(m["seed"]), f"{m['val_accuracy']:.4f}", f"{m['test_accuracy']:.4f}")
    stat_rows = Table("field", "mean (summary)", "std (summary)", "mean (metrics.json)", "std (metrics.json)")
    ok_stats = True
    for k in FIELDS:
        vals = [m[k] for m in runs]
        mean, std = statistics.fmean(vals), statistics.stdev(vals)
        s = summary["metrics"][k]
        ok_stats &= abs(s["mean"] - mean) < 1e-9 and abs(s["std"] - std) < 1e-9
        stat_rows.add_row(k, f"{s['mean']:.4f}", f"{s['std']:.4f}", f"{mean:.4f}", f"{std:.4f}")

    seeds = [s for s, _, _ in seen]
    train_orders = [_ids(_mnist(root, s)[0]) for s in seeds]
    checks = {
        "output folders -> 3, one per seed": len(folders) == N_SEEDS
        and [m["seed"] for m in runs] == [0, 1, 2],
        "summary -> mean ± std matching the three metrics.json": ok_stats and summary["seeds"] == [0, 1, 2],
        "seeds 0, 1, 2 give different train order / same validation and test sets -> yes": (
            seeds == [0, 1, 2]
            and len({tuple(o) for o in train_orders}) == N_SEEDS
            and all(v == seen[0][1] and te == seen[0][2] for _, v, te in seen)
        ),
        "summary -> carries the test number": summary["metrics"]["test_accuracy"]["mean"] is not None,
    }
    show("seed loop", "make test-seed-loop\npytest tests/test_report_seed_loop.py -s",
         {"numbers": [t, stat_rows]}, checks)
