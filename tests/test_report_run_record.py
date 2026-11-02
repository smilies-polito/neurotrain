"""Report for EV2a: a run's metrics.json is its full record. CPU only, a few seconds.

Run with ``make test-run-record``.

Seam: ``experiment._train_and_evaluate`` on a minimal FC network with the synthetic loader
(2 epochs), the metrics file written by ``save_experiment_metrics`` and read back by
``load_experiment_metrics``, and the saved ``config.yaml``.
"""

import json
import logging
import sys
from pathlib import Path

import yaml

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

EPOCH_FIELDS = ("train_time_s", "eval_time_s", "train_peak_memory_mb", "eval_peak_memory_mb")
RUN_FIELDS = ("seed", "elapsed_s", "git_hash")


def _spec(dataset: str):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name="record_demo",
        opt=False,
        trainer={"name": "bptt", "lr": 1e-3},
        model={"name": "fc_snn", "in_shape": [20], "num_classes": 4, "hidden_sizes": [8]},
        dataset={"name": dataset, "T": 5},
        runtime={
            "epochs": 2,
            "device": "cpu",
            "seed": 7,
            "batch_size": 4,
            "neurobench": False,
        },
    )


def test_run_record_report(synthetic_dataset, tmp_path, monkeypatch):
    """Epoch records carry timings and memory, the run carries seed / wall-clock / git hash,
    a missing .git is 'unknown', and an old metrics.json still loads with the new fields empty.
    Why it matters: the figure, the efficiency plot and the HPO analysis read only this file.
    """
    import experiment
    from campaign import results
    from campaign.results import (
        load_experiment_metrics,
        save_experiment_config,
        save_experiment_metrics,
    )

    seed(0)
    log = logging.getLogger("test_run_record")
    asked = "make test-run-record\npytest tests/test_report_run_record.py -s"
    spec = _spec(synthetic_dataset)

    # 1. normal run, inside the repo
    out = tmp_path / "with_git"
    out.mkdir()
    metrics = experiment._train_and_evaluate(spec, out, log)
    save_experiment_config(out, spec)
    save_experiment_metrics(out, metrics)
    saved = load_experiment_metrics(out)
    cfg = yaml.safe_load((out / "config.yaml").read_text())["record_demo"]["runtime"]
    epochs = saved["epoch_metrics"]

    # 2. run where there is no .git (HPC image): point the repo root at an empty folder
    bare = tmp_path / "no_repo"
    bare.mkdir()
    monkeypatch.setattr(results, "REPO_ROOT", bare)
    out2 = tmp_path / "without_git"
    out2.mkdir()
    metrics2 = experiment._train_and_evaluate(spec, out2, log)

    # 3. an old metrics.json, written before these fields existed
    old = tmp_path / "old"
    old.mkdir()
    (old / "metrics.json").write_text(
        json.dumps(
            {
                "name": "old",
                "test_accuracy": 0.5,
                "train_loss": 1.0,
                "elapsed_s": 3.0,
                "epoch_metrics": [
                    {"epoch": 1, "train_loss": 1.0, "train_accuracy": 0.4, "test_accuracy": 0.5}
                ],
            }
        )
    )
    loaded_old = load_experiment_metrics(old)

    show(
        "run record",
        asked,
        {
            "out": [
                f"epoch {e['epoch']}: " + "  ".join(f"{k}={e.get(k)}" for k in EPOCH_FIELDS)
                for e in epochs
            ]
            + ["run: " + "  ".join(f"{k}={saved.get(k)}" for k in RUN_FIELDS)]
            + [f"config.yaml runtime.git_hash = {cfg.get('git_hash')}"]
            + [f"no .git: git_hash = {metrics2['git_hash']}"]
            + [
                f"old file loaded: seed={loaded_old['seed']}, git_hash={loaded_old['git_hash']}, "
                f"epoch 1 train_time_s={loaded_old['epoch_metrics'][0]['train_time_s']}"
            ],
        },
        {
            "2-epoch run, epoch records: each has train_time_s, eval_time_s > 0, peak_memory null on CPU": (
                len(epochs) == 2
                and all(e["train_time_s"] > 0 and e["eval_time_s"] > 0 for e in epochs)
                and all(e[k] is None for e in epochs for k in EPOCH_FIELDS[2:])
            ),
            "run fields: seed, elapsed_s, git_hash present": (
                saved["seed"] == 7
                and saved["elapsed_s"] > 0
                and isinstance(saved["git_hash"], str)
                and saved["git_hash"] != "unknown"
                and cfg.get("git_hash") == saved["git_hash"]
            ),
            "run without .git: git_hash = unknown, run completes": (
                metrics2["git_hash"] == "unknown" and len(metrics2["epoch_metrics"]) == 2
            ),
            "old metrics.json without the new fields: loads, new fields empty": (
                all(loaded_old[k] is None for k in ("seed", "git_hash"))
                and all(loaded_old["epoch_metrics"][0][k] is None for k in EPOCH_FIELDS)
            ),
        },
    )
