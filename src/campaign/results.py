"""
Result serialization for individual experiments and campaign summaries.

Per-experiment output (written by experiment.py):
    experiments/<campaign>/<exp_name>/
        config.yaml   — resolved ExperimentSpec
        metrics.json  — accuracy, loss, machine, the final measurement pass (metrics)
        log.txt       — stdout captured during the run

Campaign-level output (written by run_exp_campaign.py):
    experiments/<campaign>/
        campaign.yaml — copy of the input config file
        summary.json  — all experiments, one dict per experiment
        summary.csv   — flat table suitable for spreadsheet analysis
"""

import csv
import json
import importlib.metadata as importlib_metadata
import subprocess
from dataclasses import asdict
from pathlib import Path

import yaml

from campaign.experiment_spec import ExperimentSpec

# Library versions recorded with every run (FW12).
TRACKED_PACKAGES = ("snntorch", "tonic")


# Folder whose git commit is recorded with every run (EV2a).
REPO_ROOT = Path(__file__).resolve().parents[2]

# Fields added by EV2a; an older metrics.json lacks them and loads with them empty (None).
RUN_FIELDS = ("seed", "git_hash", "update_count", "update_schedule", "initial_firing_rate")  # FW8a, NET5
EPOCH_FIELDS = ("train_time_s", "eval_time_s", "train_peak_memory_mb", "eval_peak_memory_mb")


def git_hash() -> str:
    """Commit hash of ``REPO_ROOT``, or "unknown" when there is no .git or no git (HPC image)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"


def experiment_dir(campaign_dir: Path, exp_name: str) -> Path:
    """Return (and create) the output directory for one experiment."""
    d = campaign_dir / "experiments" / exp_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_experiment_config(exp_dir: Path, spec: ExperimentSpec) -> None:
    """Write the resolved ExperimentSpec as config.yaml in --custom compatible format."""
    cfg = asdict(spec)
    # Record the library versions this run used (FW12), next to the other runtime settings.
    cfg["runtime"] = {
        **cfg["runtime"],
        **{f"{p}_version": importlib_metadata.version(p) for p in TRACKED_PACKAGES},
        "git_hash": git_hash(),
    }
    with open(exp_dir / "config.yaml", "w") as f:
        yaml.dump({spec.name: cfg}, f, default_flow_style=False, sort_keys=False)


def save_experiment_metrics(exp_dir: Path, metrics: dict) -> None:
    """Write per-experiment metrics as metrics.json."""
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


def load_experiment_metrics(exp_dir: Path) -> dict:
    """Load metrics.json from an experiment directory. Returns {} on failure.

    A file written before EV2a loads with the new run and epoch fields set to None.
    """
    path = exp_dir / "metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        metrics = json.load(f)
    for k in RUN_FIELDS:
        metrics.setdefault(k, None)
    for rec in metrics.get("epoch_metrics", []):
        for k in EPOCH_FIELDS:
            rec.setdefault(k, None)
    return metrics


def load_experiment_result(exp_dir: Path) -> dict:
    """Result row of one campaign cell, or {} when the cell has no complete result (D21).

    A single run or an HPO cell leaves ``metrics.json``. A final run (``runtime.n_seeds``) leaves
    ``summary.json`` and one ``seed_<s>/metrics.json`` per seed: it counts only when every seed in the
    summary has its metrics. The row carries the mean of each summarised number under its own name and
    the std under ``<name>_std``.
    """
    metrics = load_experiment_metrics(exp_dir)
    if metrics:
        return metrics
    path = exp_dir / "summary.json"
    if not path.exists():
        return {}
    try:
        summary = json.loads(path.read_text())
        folders = summary["folders"]
        if len(folders) != summary["n_seeds"] or not all((exp_dir / f / "metrics.json").exists() for f in folders):
            return {}
        row = {k: summary[k] for k in ("name", "trainer", "model", "dataset", "n_seeds")}
        for k, v in summary["metrics"].items():
            row[k], row[f"{k}_std"] = v["mean"], v["std"]
    except (KeyError, TypeError, ValueError):
        return {}
    return row


def save_campaign_summary(
    campaign_dir: Path,
    all_metrics: list[dict],
) -> None:
    """
    Write summary.json and summary.csv from a list of per-experiment metric dicts.

    Each dict is expected to have at least:
        name, trainer, model, dataset, test_accuracy, train_loss

    Nested dicts (the metrics block) are flattened with their key as prefix.
    """
    # Flatten nested dicts (metrics block, machine) for CSV
    flat_rows = [_flatten(m) for m in all_metrics]

    # JSON summary
    with open(campaign_dir / "summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # CSV summary — collect all possible columns first
    if not flat_rows:
        return
    all_keys = list(dict.fromkeys(k for row in flat_rows for k in row))
    with open(campaign_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        for row in flat_rows:
            writer.writerow(row)


def copy_input_config(campaign_dir: Path, input_path: Path) -> None:
    """Copy the input YAML file into the campaign directory as campaign.yaml."""
    dest = campaign_dir / "campaign.yaml"
    dest.write_text(input_path.read_text())


# ------------------------------------------------------------------ #
# Internal helpers                                                      #
# ------------------------------------------------------------------ #

def _flatten(d: dict, prefix: str = "") -> dict:
    """Recursively flatten nested dicts with a dot/underscore prefix."""
    result = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if prefix else k
        if isinstance(v, dict):
            result.update(_flatten(v, prefix=f"{key}_"))
        else:
            result[key] = v
    return result
