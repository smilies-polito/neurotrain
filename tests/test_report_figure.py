"""Report for EV1: Fig. 4 is rebuilt from run folders' metrics.json alone. CPU only, no training.

Run with ``make test-figure``.

Seam: ``results_figure`` (``load_runs``, ``build_cells``, ``render``, ``main``), fed hand-made run
folders. Class counts come from the dataset package, not from the run records.
"""

import json
import sys
from pathlib import Path

import pytest

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def _run(root: Path, folder: str, trainer, model, dataset, acc, seed_=None, **extra):
    """One run folder with a metrics.json; ``seed_=None`` leaves the seed field out (old record)."""
    d = root / folder
    d.mkdir(parents=True)
    rec = {
        "name": folder,
        "trainer": trainer,
        "model": model,
        "dataset": dataset,
        "test_accuracy": acc,
        "epochs": 1,
        "epoch_metrics": [],
    }
    if seed_ is not None:
        rec["seed"] = seed_
    rec.update(extra)
    (d / "metrics.json").write_text(json.dumps(rec))
    return d


def test_figure_report(tmp_path):
    """Three cells with one at chance, a three-seed cell, a duplicate seed, an old record, no README."""
    import results_figure as rf

    seed(0)
    asked = "make test-figure\npytest tests/test_report_figure.py -s"

    # 1. three cells, one at chance (MNIST has 10 classes: 0.10 is chance)
    a = tmp_path / "a"
    _run(a, "r1", "bptt", "fc_snn", "mnist", 0.97)
    _run(a, "r2", "eprop", "fc_snn", "mnist", 0.95)
    _run(a, "r3", "ostl", "fc_snn", "mnist", 0.101)
    cells = rf.build_cells(rf.load_runs(a))
    out_a = tmp_path / "out_a"
    rf.main([str(a), "--output", str(out_a)])
    flagged = {c.trainer for c in cells if c.at_chance}
    png_ok = (out_a / "fig4_heatmap.png").stat().st_size > 5000

    # 2. a cell with 3 seeds
    b = tmp_path / "b"
    for s, acc in ((0, 0.90), (1, 0.92), (2, 0.94)):
        _run(b, f"s{s}", "bptt", "fc_snn", "mnist", acc, seed_=s)
    cell_b = rf.build_cells(rf.load_runs(b))[0]
    table_b = rf.make_tables([cell_b])

    # 3. two runs, same seed, same cell
    c = tmp_path / "c"
    _run(c, "first", "bptt", "fc_snn", "mnist", 0.9, seed_=7)
    _run(c, "second", "bptt", "fc_snn", "mnist", 0.8, seed_=7)
    with pytest.raises(rf.DuplicateSeedError) as dup:
        rf.build_cells(rf.load_runs(c))
    msg = str(dup.value)

    # 4. old record: only the fields the 2026-05 paper outputs have (no seed, time, memory)
    old = tmp_path / "old"
    d = _run(old, "legacy", "bptt", "fc_snn", "mnist", 0.97)
    runs_old = rf.load_runs(old)
    old_ok = len(runs_old) == 1 and runs_old[0].seed is None

    # 5. no README, no summary file: a bare folder of run folders is enough (a, b, old above)
    bare = not any(p.name in ("README.md", "summary.csv", "summary.json") for p in a.iterdir())

    show(
        "figure",
        asked,
        {
            "in": [f"folder a: {sorted(p.name for p in a.iterdir())}"],
            "out": [
                f"cells: {[(c.trainer, round(c.mean, 3), c.at_chance) for c in cells]}",
                f"chance margin: {rf.CHANCE_MARGIN}, legend: {rf.legend()}",
                f"3-seed cell, table row: {next(l for l in table_b.splitlines() if l.startswith('| BPTT'))}",
                f"duplicate message: {msg}",
            ],
            "numbers": [f"heatmap bytes: {(out_a / 'fig4_heatmap.png').stat().st_size}"],
        },
        {
            "3 cells, one at chance: heatmap built, the chance cell flagged": (
                len(cells) == 3 and flagged == {"ostl"} and png_ok
            ),
            "cell with 3 seeds: mean ± std and n=3 shown": (
                "92.0%" in table_b and "± 2.0" in table_b and "n=3" in table_b
            ),
            "two runs, same seed, same cell: error naming both folders": (
                "first" in msg and "second" in msg
            ),
            "record without the new EV2 fields: loads": old_ok,
            "no README or summary file present: still works": bare and png_ok,
        },
    )


def test_old_records_without_seed_are_not_duplicates(tmp_path, caplog):
    """Records with no seed (D8) are all kept and averaged; only equal non-None seeds clash."""
    import logging

    import results_figure as rf

    _run(tmp_path, "o1", "bptt", "fc_snn", "mnist", 0.90)
    _run(tmp_path, "o2", "bptt", "fc_snn", "mnist", 0.80)
    with caplog.at_level(logging.WARNING):
        (cell,) = rf.build_cells(rf.load_runs(tmp_path))
    assert cell.n == 2 and abs(cell.mean - 0.85) < 1e-9
    assert any("seed" in r.message.lower() and "unknown" in r.message.lower() for r in caplog.records)
    assert "seeds unknown" in rf.make_tables([cell])


def test_dataset_without_class_count_skips_chance_flag(tmp_path, caplog):
    """A dataset missing from NUM_CLASSES must not kill the figure."""
    import logging

    import results_figure as rf

    _run(tmp_path / "in", "r", "bptt", "fc_snn", "no_such_dataset", 0.5)
    with caplog.at_level(logging.WARNING):
        (cell,) = rf.build_cells(rf.load_runs(tmp_path / "in"))
    assert cell.at_chance is False
    assert any("no_such_dataset" in r.message for r in caplog.records)
    rf.main([str(tmp_path / "in"), "--output", str(tmp_path / "out")])
    assert (tmp_path / "out" / "fig4_heatmap.png").exists()
