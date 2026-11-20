"""Report for the two-job split of the Fig. 4 heatmap (Experiment E): ``config/heatmap_a.yaml`` and
``config/heatmap_b.yaml`` together resolve to exactly the 171 experiments of ``config/heatmap.yaml``, each
once and with identical resolved specs (trainer, model, dataset, runtime, optuna), so running the two
jobs gives what one command would. CPU only, no training, a few seconds.

Run with ``make test-heatmap-split``.

Seam: campaign build (``from_benchmarking`` -> ExperimentSpec), compared as JSON.
"""

import sys
from pathlib import Path

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

CONFIG = _ROOT / "config"


def _specs(config_name):
    from campaign.campaign_builder import from_benchmarking

    return {s.name: s.to_json() for s in from_benchmarking(CONFIG / config_name)}


def test_the_two_halves_are_disjoint():
    assert not set(_specs("heatmap_a.yaml")) & set(_specs("heatmap_b.yaml"))


def test_the_two_halves_resolve_to_the_single_command_specs():
    assert {**_specs("heatmap_a.yaml"), **_specs("heatmap_b.yaml")} == _specs("heatmap.yaml")


def test_heatmap_split_report():
    seed(0)
    whole, a, b = _specs("heatmap.yaml"), _specs("heatmap_a.yaml"), _specs("heatmap_b.yaml")
    show(
        "heatmap split",
        "make test-heatmap-split\nconfig/heatmap_a.yaml + heatmap_b.yaml vs config/heatmap.yaml, no training",
        {"numbers": [f"single command {len(whole)}", f"job a {len(a)}", f"job b {len(b)}"]},
        {
            "no experiment in both jobs": not set(a) & set(b),
            "a + b -> the 171 experiments of heatmap.yaml, identical specs": {**a, **b} == whole,
        },
    )
