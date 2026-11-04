"""Report for NET5: the run record holds the firing rate of each hidden layer before training.
CPU only, a few seconds.

Run with ``make test-initial-firing-rate``.

Seam: ``experiment._train_and_evaluate`` on a tiny FC network (two hidden layers) with the
synthetic loader, read back through ``metrics.json``.
"""

import logging
import sys
from pathlib import Path

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _spec(dataset: str, threshold: float = 1.0):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name="firing_demo",
        opt=False,
        trainer={"name": "bptt", "lr": 1e-2},
        model={
            "name": "fc_snn",
            "in_shape": [20],
            "num_classes": 4,
            "hidden_sizes": [8, 6],
            "threshold": threshold,
        },
        dataset={"name": dataset, "T": 5},
        runtime={"epochs": 2, "device": "cpu", "seed": 7, "batch_size": 4, "neurobench": False},
    )


def _run(spec, tmp_path, name):
    import experiment
    from campaign.results import load_experiment_metrics, save_experiment_metrics

    out = tmp_path / name
    out.mkdir()
    save_experiment_metrics(
        out, experiment._train_and_evaluate(spec, out, logging.getLogger("test_firing"))
    )
    return load_experiment_metrics(out)


def test_initial_firing_rate_report(synthetic_dataset, tmp_path, monkeypatch):
    """Rate per hidden layer in [0, 1]; a silent network gives 0; the extra pass leaves training
    untouched. Why it matters: a layer dead at initialisation must show up in the data."""
    import experiment

    seed(0)
    asked = "make test-initial-firing-rate\npytest tests/test_report_initial_firing_rate.py -s"

    normal = _run(_spec(synthetic_dataset), tmp_path, "normal")
    silent = _run(_spec(synthetic_dataset, threshold=1e9), tmp_path, "silent")

    monkeypatch.setattr(experiment, "measure_initial_firing_rate", lambda *a, **k: None)
    without = _run(_spec(synthetic_dataset), tmp_path, "without")
    monkeypatch.undo()

    rates = normal["initial_firing_rate"]
    keys = ("train_loss", "train_accuracy", "test_accuracy")
    same = len(normal["epoch_metrics"]) == len(without["epoch_metrics"]) and all(
        a[k] == b[k]
        for a, b in zip(normal["epoch_metrics"], without["epoch_metrics"])
        for k in keys
    )

    show(
        "initial firing rate",
        asked,
        {
            "in": ["fc_snn 20 -> 8 -> 6 -> 4, bptt, T = 5, 2 epochs, seed 7"],
            "out": [
                f"metrics.json initial_firing_rate  {rates}",
                f"silent network (threshold 1e9)    {silent['initial_firing_rate']}",
                *[
                    f"epoch {a['epoch']} train_loss  with {a['train_loss']:.6f}  without {b['train_loss']:.6f}"
                    for a, b in zip(normal["epoch_metrics"], without["epoch_metrics"])
                ],
            ],
        },
        {
            "metrics.json initial_firing_rate: one value per hidden layer, in [0, 1]": (
                isinstance(rates, list)
                and len(rates) == 2
                and all(0.0 <= r <= 1.0 for r in rates)
            ),
            "silent network (threshold very high): 0 for every layer": (
                silent["initial_firing_rate"] == [0.0, 0.0]
            ),
            "training result with and without the measurement, same seed: identical": same,
        },
    )
