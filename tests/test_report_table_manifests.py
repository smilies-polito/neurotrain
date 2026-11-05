"""Report for ticket 09 (D12): the five table manifests hold exactly the 24 cells of the detailed
table. CPU only, no download, a few seconds.

Run with ``make test-table-manifests``.

Seam: ``campaign.campaign_builder.from_custom`` (the framework's own config code, the one
``run_exp_campaign.py --custom`` uses) called on ``config/table/<trainer>_hpo.yaml``, and on
deliberately wrong copies of them. The expected table below is written out by hand from
``2_detailed-table-decisions`` (amended 5 Nov), not derived from the manifests.
"""

import copy
import sys
from collections import Counter
from pathlib import Path

import yaml

from show import show

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TABLE_DIR = _ROOT / "config" / "table"
TRAINERS = ["bptt", "ottt", "tp", "decolle", "eprop"]

# dataset -> (loader name in the spec, T, batch) from config/default/datasets
DATASETS = {
    "fmnist": ("fashionmnist", 10, 128),
    "cifar10": ("cifar10", 6, 128),
    "dvsgesture": ("dvsgesture", 20, 32),
    "shd": ("shd", 100, 128),
}
# cell -> (network, dataset, model name, width or preset, trainers that run it)
CELLS = {
    "fc_fmnist": ("fc_snn", "fmnist", [800], ["bptt", "ottt", "tp", "decolle"]),
    "rc_fmnist": ("r_snn", "fmnist", [256], ["bptt", "ottt", "tp", "eprop"]),
    "conv_cifar10": ("conv_snn", "cifar10", "medium", ["bptt", "ottt", "tp", "decolle"]),
    "conv_dvsgesture": ("conv_snn", "dvsgesture", "medium", ["bptt", "ottt", "tp", "decolle"]),
    "rc_dvsgesture": ("r_snn", "dvsgesture", [1024], ["bptt", "ottt", "tp", "eprop"]),
    "rc_shd": ("r_snn", "shd", [512], ["bptt", "ottt", "tp", "eprop"]),
}
EXPECTED_PER_TRAINER = {"bptt": 6, "ottt": 6, "tp": 6, "decolle": 3, "eprop": 3}
PRUNER = {"type": "percentile", "percentile": 75, "n_warmup_steps": 15, "n_startup_trials": 10}


def expected_cells() -> dict:
    """{experiment name: expected resolved fields}, 24 entries."""
    out = {}
    for cell, (model, ds, size, trainers) in CELLS.items():
        for t in trainers:
            dname, T, batch = DATASETS[ds]
            out[f"{t}_{cell}"] = {
                "trainer": t, "model": model, "dataset": dname, "T": T, "batch_size": batch,
                "width": size if isinstance(size, list) else None,
                "preset": size if isinstance(size, str) else None,
            }
    return out


def _value(x):
    return x["value"] if isinstance(x, dict) and "value" in x else x


def describe(spec) -> dict:
    """The fields of a resolved spec that the table fixes."""
    return {
        "trainer": spec.trainer["name"],
        "model": spec.model["name"],
        "dataset": spec.dataset["name"],
        "T": _value(spec.dataset.get("T")),
        "batch_size": _value(spec.dataset.get("batch_size")),
        "width": _value(spec.model.get("hidden_sizes")),
        "preset": _value(spec.model.get("preset")),
        "opt": spec.opt,
        "n_trials": spec.optuna.get("n_trials"),
        "n_startup_trials": spec.optuna.get("n_startup_trials"),
        "sampler": spec.optuna.get("sampler"),
        "direction": spec.optuna.get("direction"),
        "pruner": spec.optuna.get("pruner"),
        "storage": spec.optuna.get("storage"),
        "epochs": spec.runtime.get("epochs"),
        "lr_schedule": spec.runtime.get("lr_schedule"),
        "select_best_epoch": spec.runtime.get("select_best_epoch"),
        "neurobench": spec.runtime.get("neurobench"),
    }


def check_manifests(paths: dict) -> list[str]:
    """Load ``{trainer: path}`` through the framework and compare to the table. Problems, as text."""
    from campaign.campaign_builder import from_custom

    problems, seen = [], Counter()
    want = expected_cells()
    for trainer, path in paths.items():
        try:
            specs = from_custom(path)
        except Exception as e:  # the framework refused the file
            problems.append(f"{trainer}: framework refused the manifest: {e}")
            continue
        for s in specs:
            seen[s.name] += 1
            got = describe(s)
            if s.name not in want:
                problems.append(f"{trainer}: unexpected cell {s.name}")
                continue
            w = want[s.name]
            for k, v in w.items():
                if got[k] != v:
                    problems.append(f"{s.name}: {k} is {got[k]!r}, table says {v!r}")
            fixed = {
                "opt": True, "n_trials": 40, "n_startup_trials": 10, "sampler": "tpe",
                "direction": "maximize", "pruner": PRUNER, "epochs": 30,
                "lr_schedule": "cosine", "select_best_epoch": True, "neurobench": False,
            }
            for k, v in fixed.items():
                if got[k] != v:
                    problems.append(f"{s.name}: {k} is {got[k]!r}, protocol says {v!r}")
            if not got["storage"] or not str(got["storage"]).startswith("journal:"):
                problems.append(f"{s.name}: storage is {got['storage']!r}, expected a journal")
            if got["trainer"] != trainer:
                problems.append(f"{s.name}: sits in the {trainer} manifest but runs {got['trainer']}")
    problems += [f"duplicate cell {n}" for n, c in seen.items() if c > 1]
    problems += [f"missing cell {n}" for n in want if n not in seen]
    return problems


def _real_paths() -> dict:
    return {t: TABLE_DIR / f"{t}_hpo.yaml" for t in TRAINERS}


def _variant(tmp_path, trainer, edit) -> list[str]:
    """Check the real manifests with the ``trainer`` one edited by ``edit(dict)``."""
    raw = yaml.safe_load((TABLE_DIR / f"{trainer}_hpo.yaml").read_text())
    raw = copy.deepcopy(raw)
    edit(raw)
    bad = tmp_path / f"{trainer}_hpo.yaml"
    bad.write_text(yaml.safe_dump(raw, sort_keys=False))
    paths = _real_paths()
    paths[trainer] = bad
    return check_manifests(paths)


def _mentions(problems, *words) -> bool:
    return any(all(w in p for w in words) for p in problems)


def test_table_manifests_report(tmp_path):
    from campaign.campaign_builder import from_custom

    asked = (
        "make test-table-manifests\n"
        "pytest tests/test_report_table_manifests.py -s\n"
        "from_custom(config/table/{bptt,ottt,tp,decolle,eprop}_hpo.yaml), then four wrong variants"
    )
    problems = check_manifests(_real_paths())
    by_trainer, all_names, rows = {}, [], []
    for t, path in _real_paths().items():
        specs = from_custom(path)
        by_trainer[t] = len(specs)
        all_names += [s.name for s in specs]
        for s in specs:
            d = describe(s)
            rows.append(
                f"{s.name:<24} {d['model']:<9} {str(d['width'] or d['preset']):<8} "
                f"T={d['T']:<3} batch={d['batch_size']:<4} {d['n_trials']}x{d['epochs']}"
            )

    first = next(iter(yaml.safe_load((TABLE_DIR / "bptt_hpo.yaml").read_text())))
    extra = _variant(tmp_path, "bptt", lambda r: r.update({"bptt_extra": copy.deepcopy(r[first]) | {"name": "bptt_extra"}}))
    budget = _variant(tmp_path, "ottt", lambda r: next(iter(r.values()))["runtime"].update(epochs=20))
    small = _variant(tmp_path, "tp", lambda r: [
        v["model"].update(preset="small") for v in r.values() if v["model"]["name"] == "conv_snn"])
    missing = _variant(tmp_path, "decolle", lambda r: r.pop(next(iter(r))))
    pruner = _variant(tmp_path, "eprop", lambda r: next(iter(r.values()))["optuna"]["pruner"].update(percentile=50))
    width = _variant(tmp_path, "bptt", lambda r: next(iter(r.values()))["model"].update(hidden_sizes=[400]))

    show(
        "table manifests",
        asked,
        {
            "through: framework-resolved cells": rows,
            "numbers": [
                f"cells by trainer: {by_trainer}",
                f"problems on the real manifests: {len(problems)}",
                f"extra cell: {extra[:1]}",
                f"wrong budget: {budget[:1]}",
                f"small Conv: {small[:1]}",
                f"missing cell: {missing[:1]}",
            ],
        },
        {
            "all five manifests: 24 cells, no duplicates": len(all_names) == 24 == len(set(all_names)),
            "cells by trainer 6/6/6/3/3 (bptt, ottt, tp, decolle, eprop)": by_trainer == EXPECTED_PER_TRAINER,
            "each cell's width, preset, T, batch, trials, epochs and pruner as in the table": problems == [],
            "extra cell: fails and names it": _mentions(extra, "bptt_extra"),
            "wrong budget (20 epochs): fails and names it": _mentions(budget, "epochs", "20"),
            "small Conv: fails and names the preset": _mentions(small, "preset", "small"),
            "missing cell: fails and names it": _mentions(missing, "missing cell decolle_"),
            "wrong pruner percentile: fails": _mentions(pruner, "pruner"),
            "wrong width: fails": _mentions(width, "width"),
        },
    )

