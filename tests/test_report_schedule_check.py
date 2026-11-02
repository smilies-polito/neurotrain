"""Report for FW8c (D14): per-step vs per-batch check for DECOLLE, TP, STSF and ETLP. CPU only.

Run with ``make test-schedule-check``.

Seam: ``experiment._train_and_evaluate`` on a tiny synthetic cell (2 epochs of N=3 batches, T=5),
once with ``update_schedule: step`` and once with ``batch`` per rule, read back through the saved
``metrics.json``. The table (rule, schedule, test accuracy, update count, wall-clock) is the
"numbers" panel. A rule that cannot do a schedule is printed as an unsupported row, with the error
it raised at build time. STSF already steps once per batch and refuses ``step`` (FW8a, D13), so
its ``step`` row is unsupported and its expectation is "step refused" instead of "counts differ".
The 1-2 real small cells run later on the lab servers; accuracy on random synthetic data is
chance-level noise and only shows that the run completed.
"""

import logging
import sys
import time
from pathlib import Path

from rich.table import Table

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

N_BATCHES = 3  # the synthetic loader's default
EPOCHS = 2
T = 5
TWO_N = EPOCHS * N_BATCHES
RULES = ("decolle", "tp", "stsf", "etlp")
SCHEDULES = ("step", "batch")


def _spec(rule: str, schedule: str, dataset: str = "synthetic"):
    from campaign.experiment_spec import ExperimentSpec

    model = {"name": "fc_snn", "in_shape": [20], "num_classes": 4, "hidden_sizes": [8]}
    if rule == "tp":
        model["out_integrator"] = True
    return ExperimentSpec(
        name=f"{rule}_{schedule}",
        opt=False,
        trainer={"name": rule, "lr": 1e-3, "update_schedule": schedule},
        model=model,
        dataset={"name": dataset, "T": T},
        runtime={"epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": 4, "neurobench": False},
    )


def _run(rule: str, schedule: str, tmp_path) -> dict:
    """One cell. A rule that cannot do the schedule gives an 'unsupported' row."""
    import experiment
    from campaign.config_check import check_spec
    from campaign.results import load_experiment_metrics, save_experiment_metrics

    spec = _spec(rule, schedule)
    row = {"rule": rule, "schedule": schedule}
    problems = check_spec(_spec(rule, schedule, "mnist"))  # the synthetic loader takes **kwargs
    if problems:
        return {**row, "unsupported": problems[0]}
    out = tmp_path / f"{rule}_{schedule}"
    out.mkdir()
    start = time.perf_counter()
    try:
        metrics = experiment._train_and_evaluate(spec, out, logging.getLogger("test_schedule_check"))
    except ValueError as e:  # trainer refused the schedule at construction (D13)
        return {**row, "unsupported": str(e)}
    wall = time.perf_counter() - start
    save_experiment_metrics(out, metrics)
    saved = load_experiment_metrics(out)
    return {
        **row,
        "accuracy": saved["test_accuracy"],
        "updates": saved["update_count"],
        "recorded_schedule": saved["update_schedule"],
        "wall_s": wall,
    }


def _table(rows) -> Table:
    t = Table("rule", "schedule", "test accuracy", "update count", "wall-clock (s)")
    for r in rows:
        if "unsupported" in r:
            t.add_row(r["rule"], r["schedule"], "unsupported", "unsupported", "-")
        else:
            t.add_row(
                r["rule"], r["schedule"], f"{r['accuracy']:.3f}", str(r["updates"]), f"{r['wall_s']:.2f}"
            )
    return t


def test_schedule_check_report(synthetic_dataset, tmp_path):
    """Four rules x two schedules on a tiny synthetic cell. Rules that can do both schedules record
    more updates on `step` than on `batch`; STSF refuses `step` and is printed as unsupported.
    Why it matters: D14 asks whether per-step and per-batch training differ for these rules before
    the heatmap is trusted; a silently fallen-back row would carry the wrong label.
    """
    seed(0)
    asked = "make test-schedule-check\npytest tests/test_report_schedule_check.py -s"
    rows = [_run(rule, sched, tmp_path) for rule in RULES for sched in SCHEDULES]
    by = {(r["rule"], r["schedule"]): r for r in rows}
    unsupported = [r for r in rows if "unsupported" in r]

    notes = [
        f"{r['rule']} + {r['schedule']}: unsupported -> {r['unsupported']}" for r in unsupported
    ] + [
        "STSF already steps once per batch (FW8a) and cannot do `step`: its `step` row is "
        "unsupported, so 7 of the ticket's 8 rows are trained. The ticket's 'update counts differ "
        "for each rule' holds for DECOLLE, TP and ETLP; for STSF it becomes 'step refused'."
    ]

    differ = {
        rule: by[rule, "step"].get("updates", 0) > by[rule, "batch"].get("updates", -1) == TWO_N
        for rule in RULES
        if rule != "stsf"
    }
    stsf_step = by["stsf", "step"]
    checks = {
        "four rules x two schedules: eight rows printed": len(rows) == 8,
        "seven rows trained: schedule recorded, accuracy in [0, 1], wall-clock > 0": (
            len(unsupported) == 1
            and all(
                r["recorded_schedule"] == r["schedule"] and 0 <= r["accuracy"] <= 1 and r["wall_s"] > 0
                for r in rows
                if "unsupported" not in r
            )
        ),
        "DECOLLE, TP, ETLP: update count on step > update count on batch (= 2N)": all(
            differ.values()
        ),
        "STSF step: unsupported row (refused, names STSF and step), batch = 2N updates": (
            "unsupported" in stsf_step
            and "stsf" in stsf_step["unsupported"].lower()
            and "step" in stsf_step["unsupported"]
            and by["stsf", "batch"].get("updates") == TWO_N
        ),
    }
    show("schedule check", asked, {"numbers": [_table(rows), *notes]}, checks)
