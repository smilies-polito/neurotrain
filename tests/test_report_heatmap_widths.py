"""Report for NET6: the heatmap (Experiment E) configs carry the widths decided on 30 Oct, for every
trainer. CPU only, no training, no download, a few seconds.

Run with ``make test-heatmap-widths``.

Seam: campaign build (``from_benchmarking`` over every trainer x FC / RC x dataset -> ExperimentSpec);
the hidden sizes are read from the resolved spec.
"""

import sys
from pathlib import Path

from rich.table import Table

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

# Written down from the 30 Oct decision (spec D10), not read back from the configs.
DATASETS = ["mnist", "fashionmnist", "cifar10+svhn", "nmnist", "dvsgesture", "dvscifar10", "shd"]
WIDTHS = {
    "fc_snn": dict(zip(DATASETS, [(256,), (800,), (1024, 512), (512,), (1024,), (1024, 512), (512,)])),
    "r_snn": dict(zip(DATASETS, [(256,), (256,), (512,), (256,), (1024,), (512,), (512,)])),
}


def _expected(dataset: str, model: str):
    key = "cifar10+svhn" if dataset in ("cifar10", "svhn") else dataset
    return WIDTHS[model][key]


def _resolved(tmp_path):
    from campaign.campaign_builder import from_benchmarking
    from helpers import write_yaml

    path = write_yaml(
        tmp_path,
        "trainers: []\nmodels: [fc_snn, r_snn]\ndatasets: [cifar10, dvscifar10, dvsgesture, fashionmnist, mnist, nmnist, shd, svhn]\nruntime: {epochs: 1, device: cpu, seed: 0}\nopt: false\n",
    )
    out = {}
    for s in from_benchmarking(path):
        h = s.model["hidden_sizes"]
        h = h["value"] if isinstance(h, dict) else h
        out[(s.trainer["name"], s.model["name"], s.dataset["name"].lower())] = tuple(h)
    return out


def test_every_heatmap_experiment_has_the_decided_widths(tmp_path):
    """Every trainer x FC/RC x dataset resolves to the NET6 widths (same for every trainer)."""
    got = _resolved(tmp_path)
    assert got, "no experiment resolved"
    bad = {k: v for k, v in got.items() if v != _expected(k[2], k[1])}
    assert not bad, f"unexpected widths: {bad}"


def test_heatmap_widths_report(tmp_path):
    seed(0)
    got = _resolved(tmp_path)
    trainers = sorted({k[0] for k in got})

    table = Table("model", "dataset", "expected", "resolved (all trainers)")
    for model in WIDTHS:
        for ds in sorted({k[2] for k in got if k[1] == model}):
            vals = {v for k, v in got.items() if k[1] == model and k[2] == ds}
            table.add_row(model, ds, "-".join(map(str, _expected(ds, model))),
                          " / ".join("-".join(map(str, v)) for v in sorted(vals)))

    bad = [k for k, v in got.items() if v != _expected(k[2], k[1])]
    covered = {(k[1], k[2]) for k in got}
    show(
        "heatmap widths",
        "make test-heatmap-widths\nevery trainer x fc_snn / r_snn x every dataset, benchmark-mode build, no training",
        {
            "through (hidden sizes per model and dataset)": [table],
            "numbers": [
                f"trainers {len(trainers)} . resolved experiments {len(got)} . model-dataset cells {len(covered)}",
                f"experiments off the table {len(bad)}",
            ],
        },
        {
            "every heatmap experiment: resolved hidden sizes -> the table above, for every trainer": not bad
            and len(covered) == 16,
        },
    )
