"""Report: cosine LR, best-validation epoch, its weights saved, test once. CPU only.

Run with ``make test-cosine-best-val``.

Seam: ``experiment._train_and_evaluate`` on a tiny synthetic cell (BPTT, FC, 4 epochs, T = 5), read
back through the returned / saved ``metrics.json`` and the weights file it names. ``experiment.evaluate``
is wrapped by a recorder that notes which loader each call got and a fingerprint of the weights at
that moment, then calls the real function. A second run switches schedule and selection off.
"""

import logging
import math
import sys
from pathlib import Path

import torch
from rich.table import Table

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EPOCHS = 4
LR = 1e-2


def _spec(**runtime):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name="cosine_best_val",
        opt=False,
        trainer={"name": "bptt", "lr": LR},
        model={"name": "fc_snn", "in_shape": [20], "num_classes": 4, "hidden_sizes": [8]},
        dataset={"name": "synthetic", "T": 5},
        runtime={
            "epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": 4, "metrics": False,
            **runtime,
        },
    )


def _fingerprint(network) -> float:
    return float(sum(p.double().sum() for p in network.state_dict().values()))


class _Recorder:
    """Wraps experiment.evaluate: remembers (split, accuracy, weights fingerprint) per call."""

    def __init__(self, real, test_loader_id):
        self.real, self.test_id, self.calls = real, test_loader_id, []

    def __call__(self, network, loader, device, progress=False):
        out = self.real(network, loader, device, progress=progress)
        split = "test" if id(loader) == self.test_id else "val_or_train"
        self.calls.append((split, out["accuracy"], _fingerprint(network)))
        return out


def _run(tmp_path, monkeypatch, name, **runtime):
    import experiment
    from campaign.results import load_experiment_metrics, save_experiment_metrics
    from datasets import LOADER_REGISTRY

    rec = _Recorder(experiment.evaluate, None)
    real_load = LOADER_REGISTRY["synthetic"]

    def spy_loader(**kw):
        out = real_load(**kw)
        rec.test_id = id(out[2])
        return out

    LOADER_REGISTRY["synthetic"] = spy_loader
    monkeypatch.setattr(experiment, "evaluate", rec)
    out = tmp_path / name
    out.mkdir()
    metrics = experiment._train_and_evaluate(_spec(**runtime), out, logging.getLogger("cosine_best_val"))
    save_experiment_metrics(out, metrics)
    return load_experiment_metrics(out), rec, out


def _reloaded_val_accuracy(path) -> float:
    """Fresh network + the saved weights, scored on the (deterministic) synthetic validation set."""
    from campaign.training_loop import evaluate
    from datasets import LOADER_REGISTRY
    from networks import NETWORK_REGISTRY

    net = NETWORK_REGISTRY["fc_snn"](in_shape=[20], num_classes=4, hidden_sizes=[8])
    net.load_state_dict(torch.load(path, map_location="cpu"))
    _, val, _ = LOADER_REGISTRY["synthetic"](batch_size=4, T=5)
    return evaluate(net, val, torch.device("cpu"))["accuracy"]


def test_cosine_best_val_report(synthetic_dataset, tmp_path, monkeypatch):
    """Default run: cosine LR, best-val epoch reported with its weights, one test evaluation on them.
    Switched off: constant LR, last epoch, still one test evaluation.
    Why it matters: the numbers must not be limited by the training protocol, and the test
    set must not steer any choice.
    """
    seed(0)
    asked = "make test-cosine-best-val\npytest tests/test_report_cosine_best_val.py -s"
    m, rec, out = _run(tmp_path, monkeypatch, "on")
    em = m["epoch_metrics"]
    lrs = [e["lr"] for e in em]
    cosine = [LR * (1 + math.cos(math.pi * (e - 1) / EPOCHS)) / 2 for e in range(1, EPOCHS + 1)]
    vals = [e["val_accuracy"] for e in em]
    expected_best = vals.index(max(vals)) + 1  # first epoch with the highest validation accuracy
    tests = [c for c in rec.calls if c[0] == "test"]
    reload_acc = _reloaded_val_accuracy(m["best_weights_path"])

    net_saved = torch.load(m["best_weights_path"], map_location="cpu")
    weights_fp = float(sum(p.double().sum() for p in net_saved.values()))

    m2, rec2, _ = _run(tmp_path, monkeypatch, "off", lr_schedule="constant", select_best_epoch=False)
    lrs2 = [e["lr"] for e in m2["epoch_metrics"]]
    tests2 = [c for c in rec2.calls if c[0] == "test"]

    t = Table("epoch", "lr", "cosine", "val accuracy")
    for e, (a, b, v) in enumerate(zip(lrs, cosine, vals), 1):
        t.add_row(str(e), f"{a:.6f}", f"{b:.6f}", f"{v:.3f}")
    notes = [
        f"best_epoch = {m['best_epoch']} (expected {expected_best}); weights: {m['best_weights_path']}",
        f"reloaded weights: validation accuracy {reload_acc:.3f} vs recorded {m['val_accuracy']:.3f}",
        f"test evaluations: {len(tests)}; test accuracy {m['test_accuracy']}",
        f"off: lr {lrs2}, best_epoch {m2['best_epoch']}, test evaluations {len(tests2)}",
    ]
    checks = {
        "LR per epoch -> follows the cosine, ends near 0": (
            all(abs(a - b) < 1e-9 for a, b in zip(lrs, cosine)) and lrs[-1] < 0.2 * LR
        ),
        "metrics.json best_epoch -> the epoch with the highest validation accuracy": (
            m["best_epoch"] == expected_best and m["val_accuracy"] == max(vals)
        ),
        "saved weights reloaded -> same validation accuracy as recorded": (
            Path(m["best_weights_path"]).is_file() and abs(reload_acc - m["val_accuracy"]) < 1e-9
        ),
        "final run: test evaluations -> exactly 1, on the best-validation weights": (
            len(tests) == 1 and abs(tests[0][2] - weights_fp) < 1e-9
            and m["test_accuracy"] == tests[0][1]
        ),
        "schedule and selection switched off -> constant LR, last epoch reported": (
            all(abs(x - LR) < 1e-12 for x in lrs2) and m2["best_epoch"] == EPOCHS
            and len(tests2) == 1
        ),
    }
    show("cosine + best validation", asked, {"numbers": [t, *notes]}, checks)


def test_hpo_trial_and_figure_without_test_number(synthetic_dataset, tmp_path, fake_trial):
    """An HPO trial has no test number and saves no weights; results_figure skips such a record."""
    import json

    import experiment
    from results_figure import load_runs

    seed(0)
    out = tmp_path / "trial"
    out.mkdir()
    m = experiment._train_and_evaluate(_spec(), out, logging.getLogger("cosine_best_val"), trial=fake_trial())
    folder = tmp_path / "runs" / "a"
    folder.mkdir(parents=True)
    rec = {"trainer": "bptt", "model": "fc_snn", "dataset": "mnist", "test_accuracy": None, "seed": 1}
    (folder / "metrics.json").write_text(json.dumps(rec))
    ok = folder.parent / "b"
    ok.mkdir()
    (ok / "metrics.json").write_text(json.dumps({**rec, "test_accuracy": 0.5}))
    runs = load_runs(tmp_path / "runs")
    checks = {
        "HPO trial: test_accuracy None, best_epoch recorded, no weights file": (
            m["test_accuracy"] is None and m["best_epoch"] >= 1 and m["best_weights_path"] is None
        ),
        "results_figure: record without a test number skipped, the other kept": (
            [r.accuracy for r in runs] == [0.5]
        ),
    }
    show("no test number", "pytest tests/test_report_cosine_best_val.py -s", {"numbers": [str(len(runs))]}, checks)
