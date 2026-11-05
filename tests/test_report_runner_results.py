"""Report for ticket 06 (D16, D21): the campaign runner's exit status and recognition of final runs.

Run with ``make test-runner-results``.

Seam: ``run_exp_campaign.py`` run as a process (``main()`` with real argv), a real custom-mode YAML,
and a stubbed training step (``_run_inline`` writes the files a real run would leave). CPU, no data.
Stubs by cell name: ``boom*`` raises, ``plain*`` writes metrics.json, ``final5`` writes five seed
folders and a summary.json, ``final5gap`` the same with seed_3 missing, ``hpo`` writes what an HPO cell
leaves (the best trial's metrics.json copied to the cell folder).
"""

import csv
import subprocess
import sys
import textwrap
from pathlib import Path

from rich.table import Table

from show import show

_ROOT = Path(__file__).resolve().parent.parent

DRIVER = """
import json, sys
sys.path.insert(0, {root!r})
import run_exp_campaign as r

def metrics(name, acc):
    return {{"name": name, "trainer": "bptt", "model": "fc_snn", "dataset": "mnist",
            "val_accuracy": acc, "test_accuracy": acc, "train_loss": 0.1}}

def stub(spec, out):
    n = spec.name
    if n.startswith("boom"):
        raise RuntimeError("diverged")
    if n.startswith("final5"):
        for s in range(5):
            if n == "final5gap" and s == 3:
                continue
            (out / f"seed_{{s}}").mkdir()
            (out / f"seed_{{s}}" / "metrics.json").write_text(json.dumps(metrics(n, 0.9) | {{"seed": s}}))
        summary = {{"name": n, "trainer": "bptt", "model": "fc_snn", "dataset": "mnist", "n_seeds": 5,
                   "seeds": list(range(5)), "folders": [f"seed_{{s}}" for s in range(5)],
                   "metrics": {{"test_accuracy": {{"mean": 0.9, "std": 0.01}},
                               "val_accuracy": {{"mean": 0.88, "std": 0.02}},
                               "train_loss": {{"mean": 0.1, "std": 0.0}}}}}}
        (out / "summary.json").write_text(json.dumps(summary))
        return
    (out / "metrics.json").write_text(json.dumps(metrics(n, 0.8)))

r._run_inline = stub
r.main()
"""

CELL = """\
{n}:
  opt: false
  trainer: {{name: bptt}}
  model: {{name: fc_snn, in_shape: [20], num_classes: 4, hidden_sizes: [8]}}
  dataset: {{name: MNIST, T: 5}}
  runtime: {{epochs: 1, device: cpu, batch_size: 4, neurobench: false}}
"""


def _run(tmp_path, label, names):
    cfg = tmp_path / f"{label}.yaml"
    cfg.write_text("".join(CELL.format(n=n) for n in names))
    driver = tmp_path / "driver.py"
    driver.write_text(DRIVER.format(root=str(_ROOT)))
    out = tmp_path / f"out_{label}"
    proc = subprocess.run(
        [sys.executable, str(driver), "--custom", str(cfg), "--name", label, "--output", str(out),
         "--no-progress"],
        capture_output=True, text=True, cwd=_ROOT, timeout=300,
    )
    rows = []
    summary = out / label / "summary.csv"
    if summary.exists():
        rows = list(csv.DictReader(summary.open()))
    return proc, proc.stdout, rows


def _failed_block(text):
    return text.split("Failed experiments:")[-1] if "Failed experiments:" in text else ""


def test_runner_results_report(tmp_path):
    scenarios = {
        "two cells, both pass": ["plain_a", "plain_b"],
        "first cell raises, second passes": ["boom_a", "plain_b"],
        "five-seed cell": ["final5"],
        "five-seed cell with a missing seed folder": ["final5gap"],
        "HPO cell": ["hpo"],
    }
    res = {k: _run(tmp_path, f"s{i}", v) for i, (k, v) in enumerate(scenarios.items())}

    t = Table("scenario", "exit", "summary rows", "named as failed")
    for k, (p, text, rows) in res.items():
        t.add_row(k, str(p.returncode), ", ".join(r["name"] for r in rows) or "-",
                  ", ".join(n for n in scenarios[k] if n in _failed_block(text)) or "-")

    p1, _, r1 = res["two cells, both pass"]
    p2, t2, r2 = res["first cell raises, second passes"]
    p3, _, r3 = res["five-seed cell"]
    p4, t4, r4 = res["five-seed cell with a missing seed folder"]
    p5, _, r5 = res["HPO cell"]
    checks = {
        "two cells, both pass -> exit 0": p1.returncode == 0 and len(r1) == 2,
        "first cell raises, second passes -> second still runs, exit non-zero, log names the first": (
            p2.returncode != 0 and [r["name"] for r in r2] == ["plain_b"]
            and "boom_a" in _failed_block(t2)),
        "five-seed cell -> counted as a pass, one row in the campaign summary": (
            p3.returncode == 0 and len(r3) == 1 and r3[0]["name"] == "final5"
            and abs(float(r3[0]["test_accuracy"]) - 0.9) < 1e-9),
        "five-seed cell with a missing seed folder -> counted as failed, exit non-zero": (
            p4.returncode != 0 and r4 == [] and "final5gap" in _failed_block(t4)),
        "HPO cell -> behaves as before": (
            p5.returncode == 0 and len(r5) == 1 and abs(float(r5[0]["test_accuracy"]) - 0.8) < 1e-9),
    }
    show("runner results", "make test-runner-results\npytest tests/test_report_runner_results.py -s",
         {"numbers": [t]}, checks)
