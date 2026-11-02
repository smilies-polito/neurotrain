"""Report for EV2b: every run fills its own ``log.txt``, and an Optuna run saves its settings.
CPU only, a few seconds.

Run with ``make test-log-optuna``.

Seam: ``run_exp_campaign._run_inline`` after the campaign runner has configured logging (the
case that left ``log.txt`` empty), and ``experiment.main`` for the Optuna run, both with the
synthetic loader on a minimal FC network.
"""

import logging
import sys
from pathlib import Path

import yaml

from progress import track
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _spec(dataset: str, name: str, opt: bool = False, epochs: int = 2):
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
        runtime={
            "epochs": epochs,
            "device": "cpu",
            "seed": 0,
            "batch_size": 4,
            "neurobench": False,
        },
        optuna={"n_trials": 3, "direction": "maximize", "sampler": "random"} if opt else {},
    )


def _campaign_logging():
    """What ``run_exp_campaign.main`` does before running anything: configure the root logger."""
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def test_log_optuna_report(synthetic_dataset, tmp_path):
    """Two runs through the campaign runner's inline path, then a 3-trial Optuna run."""
    import experiment
    import run_exp_campaign

    seed(0)
    asked = "make test-log-optuna\npytest tests/test_report_log_optuna.py -s"
    root = logging.getLogger()
    saved_handlers, saved_level = list(root.handlers), root.level
    try:
        _campaign_logging()
        base_handlers = len(root.handlers)
        outs = {}
        for name in track(["first", "second"], label="inline runs", total=2):
            out = tmp_path / name
            out.mkdir()
            run_exp_campaign._run_inline(_spec(synthetic_dataset, name), out)
            outs[name] = out
        logs = {k: (v / "log.txt").read_text() for k, v in outs.items()}
        leaked = len(root.handlers) - base_handlers

        opt_out = tmp_path / "opt"
        opt_out.mkdir()
        spec_path = tmp_path / "opt_spec.json"
        spec_path.write_text(_spec(synthetic_dataset, "opt_demo", opt=True, epochs=1).to_json())
        experiment.main(str(spec_path), str(opt_out))
    finally:
        for h in list(root.handlers):
            root.removeHandler(h)
        for h in saved_handlers:
            root.addHandler(h)
        root.setLevel(saved_level)

    cfg = yaml.safe_load((opt_out / "config.yaml").read_text())
    top = cfg["opt_demo"] if "opt_demo" in cfg else next(iter(cfg.values()))
    best_file = opt_out / "optuna" / "best_params.yaml"
    best = yaml.safe_load(best_file.read_text()) if best_file.exists() else {}

    epoch_lines = [ln for ln in logs["first"].splitlines() if "Epoch" in ln]
    show(
        "log and optuna",
        asked,
        {
            "numbers": [
                f"log.txt chars, first run: {len(logs['first'])}, second run: {len(logs['second'])}",
                f"epoch lines in first log: {len(epoch_lines)}",
                f"root handlers left behind by the two runs: {leaked}",
                f"optuna block in experiment config.yaml: {top.get('optuna')}",
                f"best params file: {best}",
            ],
        },
        {
            "run through the campaign runner: log.txt non-empty, contains the epoch lines": len(
                epoch_lines
            )
            >= 2,
            "two runs in a row in one process: second log has no lines of the first": (
                "Starting experiment: first" in logs["first"]
                and "Starting experiment: second" in logs["second"]
                and "Starting experiment: first" not in logs["second"]
                and leaked == 0
            ),
            "short Optuna run (3 trials): experiment folder has the Optuna settings and best params": (
                top.get("optuna", {}).get("n_trials") == 3
                and top["optuna"].get("sampler") == "random"
                and "lr" in str(best)
            ),
        },
    )
