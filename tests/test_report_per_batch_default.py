"""Report for FW8b: every trainer takes one optimizer step per batch by default. CPU only, seconds.

Run with ``make test-per-batch-default``.

Seam: ``experiment._train_and_evaluate`` (synthetic loader, 2 epochs of N=3 batches, T=5) for each
trainer, read back through the saved ``metrics.json``. Per trainer: left on default, ``batch`` on
the same seed and, where the rule is per-step, ``update_schedule: step``. The network's parameters
are compared before and after to show training moved them.
"""

import logging
import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

N_BATCHES = 3  # the synthetic loader's default
EPOCHS = 2
T = 5
TWO_N = EPOCHS * N_BATCHES

# Trainers that stepped per time step before FW8b; the others already step once per batch.
PER_STEP = ("eprop", "ostl", "ottt", "tp", "ell")  # grows one trainer per FW8b commit
ALREADY_PER_BATCH = ("stsf", "esd_rtrl", "osttp")


def _spec(trainer: str, schedule: str | None):
    from campaign.experiment_spec import ExperimentSpec

    model = {"name": "fc_snn", "in_shape": [20], "num_classes": 4, "hidden_sizes": [8]}
    if trainer == "eprop":
        model["name"] = "r_snn"
    if trainer == "tp":
        model["out_integrator"] = True
    t = {"name": trainer, "lr": 1e-3}
    if schedule is not None:
        t["update_schedule"] = schedule
    return ExperimentSpec(
        name=f"{trainer}_{schedule}",
        opt=False,
        trainer=t,
        model=model,
        dataset={"name": "synthetic", "T": T},
        runtime={"epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": 4, "neurobench": False},
    )


def _run(trainer: str, schedule: str | None, tmp_path):
    """Run one cell; returns (saved metrics, did the network's parameters change)."""
    import experiment
    from campaign.results import load_experiment_metrics, save_experiment_metrics
    from trainers import TRAINER_REGISTRY

    built = []
    real = TRAINER_REGISTRY[trainer]

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._w0 = [p.detach().clone() for p in self.network.parameters()]
            built.append(self)

    Spy.__name__ = real.__name__  # error messages name the trainer
    TRAINER_REGISTRY[trainer] = Spy
    try:
        out = tmp_path / f"{trainer}_{schedule}"
        out.mkdir()
        log = logging.getLogger("test_per_batch_default")
        save_experiment_metrics(out, experiment._train_and_evaluate(_spec(trainer, schedule), out, log))
    finally:
        TRAINER_REGISTRY[trainer] = real
    tr = built[0]
    moved = any(not torch.equal(a, b) for a, b in zip(tr._w0, tr.network.parameters()))
    return load_experiment_metrics(out), moved


def test_per_batch_default_report(synthetic_dataset, tmp_path):
    """Each trainer left on default: 2 epochs of N batches record 2N updates; `step` records more
    where the rule is per-step; batch and step on the same seed both finish and move the weights.
    Why it matters: the heatmap compares gradient quality only if every cell takes the same number
    of optimizer steps.
    """
    seed(0)
    asked = "make test-per-batch-default\npytest tests/test_report_per_batch_default.py -s"
    lines, checks = [], {}
    for name in PER_STEP + ALREADY_PER_BATCH:
        default, moved_d = _run(name, None, tmp_path)
        batch, moved_b = _run(name, "batch", tmp_path)
        step = moved_s = None
        if name in PER_STEP:
            step, moved_s = _run(name, "step", tmp_path)
        lines.append(
            f"{name:9s} default: {default['update_schedule']}/{default['update_count']}  "
            f"batch: {batch['update_schedule']}/{batch['update_count']}  "
            + (
                f"step: {step['update_schedule']}/{step['update_count']}"
                if step
                else "step: n/a (already per batch)"
            )
            + f"  weights moved: {moved_d}/{moved_b}/{moved_s}"
        )
        checks[f"{name}: default schedule, 2 epochs of N batches: update count = 2N"] = (
            default["update_count"] == TWO_N and default["update_schedule"] == "batch" and moved_d
        )
        if name in PER_STEP:
            checks[f"{name}: schedule step: update count > 2N"] = (
                step["update_schedule"] == "step" and step["update_count"] > TWO_N
            )
            checks[f"{name}: batch vs step on the same seed: both complete, weights change"] = (
                batch["update_count"] == TWO_N
                and len(batch["epoch_metrics"]) == len(step["epoch_metrics"]) == EPOCHS
                and moved_b
                and moved_s
            )
        else:
            checks[f"{name}: already one step per batch: explicit batch gives the same count"] = (
                batch["update_count"] == TWO_N and moved_b
            )

    show("per-batch default", asked, {"out": lines}, checks)
