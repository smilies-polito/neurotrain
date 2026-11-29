"""FW6 (D19): each dataset YAML sets the batch size every trainer uses. Run with
``make test-batch-per-dataset``. CPU only, seconds, no training.

Seam: campaign build (``from_benchmarking`` over every trainer, model and dataset -> ExperimentSpec)
read through ``experiment.batch_size_of``, the function ``experiment.py`` takes the loader and
trainer batch size from.
"""

import sys
from pathlib import Path

from rich.table import Table

from progress import track
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# D19, written out independently of the YAMLs.
EXPECTED = {
    "mnist": 128,
    "fashionmnist": 128,
    "cifar10": 128,
    "svhn": 128,
    "nmnist": 128,
    "shd": 128,
    "dvscifar10": 64,
    "dvsgesture": 32,
}

ALL = "trainers: []\nmodels: []\ndatasets: [cifar10, dvscifar10, dvsgesture, fashionmnist, mnist, nmnist, shd, svhn]\nruntime: {epochs: 1, device: cpu}\n"


def _all_specs(tmp_path):
    from helpers import build_campaign

    return build_campaign(tmp_path, ALL, mode="benchmarking")


def _seen(specs):
    """{dataset: {(trainer, batch size), ...}} over every resolved experiment."""
    from experiment import batch_size_of

    out = {}
    for s in specs:
        out.setdefault(s.dataset["name"], set()).add(
            (s.trainer["name"], batch_size_of(s))
        )
    return out


def test_every_trainer_gets_its_datasets_batch_size(tmp_path):
    seen = _seen(_all_specs(tmp_path))
    assert set(seen) == set(EXPECTED)
    for ds, pairs in seen.items():
        assert {b for _, b in pairs} == {EXPECTED[ds]}, (ds, pairs)


def test_no_trainer_section_sets_a_batch_size(tmp_path):
    bad = [s.name for s in _all_specs(tmp_path) if "batch_size" in s.trainer]
    assert not bad, bad


def test_user_batch_size_in_the_dataset_block_wins(tmp_campaign):
    from experiment import batch_size_of

    spec = tmp_campaign(
        """
        e:
          trainer: {name: bptt}
          model: {name: fc_snn}
          dataset: {name: MNIST, batch_size: 16}
          runtime: {epochs: 1, device: cpu}
        """
    )[0]
    assert batch_size_of(spec) == 16


def test_batch_per_dataset_report(tmp_path):
    seed(0)
    specs = _all_specs(tmp_path)
    seen = _seen(specs)
    in_trainer = sorted({s.trainer["name"] for s in specs if "batch_size" in s.trainer})

    table = Table("dataset", "expected", "resolved", "trainers", "experiments")
    for ds in track(sorted(EXPECTED), label="datasets", total=len(EXPECTED)):
        pairs = seen.get(ds, set())
        sizes = sorted({b for _, b in pairs})
        table.add_row(
            ds,
            str(EXPECTED[ds]),
            ",".join(map(str, sizes)) or "-",
            str(len({t for t, _ in pairs})),
            str(sum(1 for s in specs if s.dataset["name"] == ds)),
        )

    checks = {
        f"{ds}: resolved batch size, every trainer -> {EXPECTED[ds]}": bool(seen.get(ds))
        and {b for _, b in seen[ds]} == {EXPECTED[ds]}
        for ds in EXPECTED
    }
    checks["trainer section setting its own batch size -> no longer present"] = not in_trainer
    show(
        "batch size per dataset",
        "make test-batch-per-dataset\nbenchmark mode, all trainers x models x datasets, no training",
        {
            "through (dataset . expected . resolved . trainers . experiments)": [table],
            "numbers": [f"experiments resolved {len(specs)} . trainer sections with batch_size {len(in_trainer)}"],
        },
        checks,
    )
