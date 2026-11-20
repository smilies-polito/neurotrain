"""Report for the Fig. 4 heatmap rerun config (Experiment E, 19 Nov 2026): ``config/heatmap.yaml``
resolves to 171 experiments, Conv defaults to the medium preset, and RC has the same width for every
trainer (E-prop included). CPU only, no training, a few seconds.

Run with ``make test-heatmap-config``.

Seam: campaign build (``from_benchmarking("config/heatmap.yaml")`` -> ExperimentSpec).
"""

import sys
from collections import Counter
from pathlib import Path

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

CONFIG = _ROOT / "config" / "heatmap.yaml"
EXPECTED_EXPERIMENTS = 171  # counted by hand from the compatibility rules in the plan
CONV_TRAINERS = {"bptt", "decolle", "esd_rtrl", "ottt", "tp"}  # no ETLP/OSTL/OSTTP/STSF/E-prop on conv


def _specs():
    from campaign.campaign_builder import from_benchmarking

    return {(s.trainer["name"], s.model["name"], s.dataset["name"].lower()): s for s in from_benchmarking(CONFIG)}


def _value(v):
    return v["value"] if isinstance(v, dict) else v


def test_heatmap_config_has_171_experiments():
    assert len(_specs()) == EXPECTED_EXPERIMENTS


def test_conv_cells_use_the_medium_preset_without_widths():
    conv = {k: s for k, s in _specs().items() if k[1] == "conv_snn"}
    assert {k[0] for k in conv} == CONV_TRAINERS
    assert all("shd" != k[2] for k in conv)
    assert all(_value(s.model["preset"]) == "medium" and "hidden_sizes" not in s.model for s in conv.values())


def test_eprop_and_bptt_rc_share_the_same_width():
    got = _specs()
    assert _value(got[("eprop", "r_snn", "shd")].model["hidden_sizes"]) == [512]
    assert _value(got[("bptt", "r_snn", "shd")].model["hidden_sizes"]) == [512]


def test_heatmap_config_report():
    seed(0)
    got = _specs()
    per_trainer = Counter(k[0] for k in got)
    conv = [s for k, s in got.items() if k[1] == "conv_snn"]
    show(
        "heatmap config",
        "make test-heatmap-config\nconfig/heatmap.yaml through from_benchmarking, no training",
        {"numbers": [f"experiments {len(got)}", *(f"{t:9s} {n}" for t, n in sorted(per_trainer.items()))]},
        {
            f"config/heatmap.yaml -> {EXPECTED_EXPERIMENTS} experiments": len(got) == EXPECTED_EXPERIMENTS,
            "every conv_snn cell -> preset medium, no hidden_sizes": all(
                _value(s.model["preset"]) == "medium" and "hidden_sizes" not in s.model for s in conv
            ),
        },
    )
