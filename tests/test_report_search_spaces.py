"""FW5: the table trainers' search spaces lose the knobs that do nothing. Run with
``make test-search-spaces``. CPU only, no dataset download, no training, a few seconds.

Seam: campaign build (``from_benchmarking`` / ``from_custom`` -> ExperimentSpec.trainer, or
``ConfigError``) and the Optuna suggestion step (``optuna_opt.suggest_from_cfg``) on a real study.
"""

from pathlib import Path

import optuna
import pytest

from progress import track
from show import seed, show

CONFIG = Path(__file__).resolve().parents[1] / "config"
TABLE_TRAINERS = [
    "bptt", "decolle", "eprop", "esd_rtrl", "etlp", "ostl", "osttp", "ottt", "stsf", "tp", "tess",
]
N_SAMPLES = 1000
# The five rules of the detailed table (spec 8_launch-fixes, D1/D2).
DETAILED_TABLE = ["bptt", "decolle", "eprop", "ottt", "tp"]


def _search_space(trainer: str) -> dict:
    """Trainer block of the first benchmarking experiment, tunable blocks only."""
    from campaign.campaign_builder import from_benchmarking

    block = from_benchmarking(CONFIG / "benchmarking" / f"{trainer}.yaml")[0].trainer
    return {
        k: v for k, v in block.items() if isinstance(v, dict) and v.get("type")
    }


def _samples(trainer: str, key: str, n: int = N_SAMPLES) -> list[float]:
    from campaign.optuna_opt import suggest_from_cfg

    space = {key: _search_space(trainer)[key]}
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = []
    for _ in range(n):
        trial = study.ask()
        out.append(suggest_from_cfg(space, trial)[key])
        study.tell(trial, 0.0)
    return out


def _eprop_with(tmp_campaign, line: str):
    return tmp_campaign(
        f"""
        e:
          trainer:
            name: eprop
{line}
          model:
            name: r_snn
          dataset:
            name: MNIST
          runtime: {{epochs: 1, device: cpu, seed: 0}}
        """
    )


# ── one behaviour per test ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "trainer,dead",
    [("decolle", {"delta"}), ("eprop", {"gamma", "lr_layer_norm"})],
)
def test_dead_knobs_are_not_searched(trainer, dead):
    assert not dead & set(_search_space(trainer))


def test_dead_knobs_keep_their_fixed_value():
    from campaign.campaign_builder import from_benchmarking

    eprop = from_benchmarking(CONFIG / "benchmarking" / "eprop.yaml")[0].trainer
    decolle = from_benchmarking(CONFIG / "benchmarking" / "decolle.yaml")[0].trainer
    assert eprop["gamma"] == 0.3
    assert "lr_layer_norm" not in eprop
    assert decolle["delta"] == 0.5


def test_real_knobs_stay_searched():
    assert {"lr", "g_scale", "surrogate_scale"} <= set(_search_space("decolle"))
    assert "lr" in _search_space("eprop")
    assert {"lr", "loss_lambda"} <= set(_search_space("ottt"))


def test_ottt_loss_lambda_can_reach_zero():
    samples = _samples("ottt", "loss_lambda")
    assert min(samples) == 0.0
    assert max(samples) > 0.3


def _lr_block(trainer: str) -> dict:
    from campaign.campaign_builder import from_benchmarking

    return from_benchmarking(CONFIG / "benchmarking" / f"{trainer}.yaml")[0].trainer["lr"]


@pytest.mark.parametrize("trainer", DETAILED_TABLE)
def test_lr_range_is_the_same_for_every_table_trainer(trainer):
    block = _lr_block(trainer)
    assert (block["min"], block["max"], block.get("log")) == (1e-5, 1e-1, True)


def test_tp_default_lr_is_the_papers():
    assert _lr_block("tp")["value"] == 1e-4


@pytest.mark.parametrize("trainer", DETAILED_TABLE)
def test_weight_decay_is_not_searched(trainer):
    assert "weight_decay" not in _search_space(trainer)


def test_eprop_lr_layer_norm_is_rejected_naming_the_key(tmp_campaign):
    from campaign.experiment_spec import ConfigError

    with pytest.raises(ConfigError) as info:
        _eprop_with(tmp_campaign, "            lr_layer_norm: [1.0, 1.0, 1.0]")
    assert "lr_layer_norm" in str(info.value)


# ── report ───────────────────────────────────────────────────────────────────


def test_search_spaces_report(tmp_campaign):
    from campaign.experiment_spec import ConfigError

    seed(0)
    spaces = {t: _search_space(t) for t in track(TABLE_TRAINERS, label="search spaces")}
    rows = [f"{t:<9} {', '.join(sorted(s)) or '(none)'}" for t, s in spaces.items()]

    samples = _samples("ottt", "loss_lambda")
    n_zero = sum(1 for s in samples if s == 0.0)
    block = spaces["ottt"]["loss_lambda"]

    try:
        _eprop_with(tmp_campaign, "            lr_layer_norm: [1.0, 1.0, 1.0]")
        error = "no error"
    except ConfigError as e:
        error = " ".join(str(e).split())

    lr = {t: _lr_block(t) for t in DETAILED_TABLE}
    lr_rows = [f"{t:<9} {b['min']:g} to {b['max']:g}  default {b['value']:g}" for t, b in lr.items()]
    wd = [t for t in DETAILED_TABLE if "weight_decay" in spaces[t]]

    dead_decolle = {"delta"} & set(spaces["decolle"])
    dead_eprop = {"gamma", "lr_layer_norm"} & set(spaces["eprop"])

    show(
        "search spaces",
        "make test-search-spaces\n"
        "resolve every table trainer's benchmarking search space; no training",
        {
            "in": ["trainer   tunable keys (type set, not null)"],
            "through": rows,
            "out": [
                f"OTTT loss_lambda block  {block}",
                f"samples  {N_SAMPLES}",
                f"min      {min(samples):.3f}",
                f"max      {max(samples):.3f}",
                f"equal 0  {n_zero}",
                "E-prop with lr_layer_norm:",
                error,
                "learning-rate range of each table trainer:",
                *lr_rows,
                f"weight_decay in a table trainer's search space  {wd or 'absent'}",
            ],
        },
        {
            "tunable keys of DECOLLE / E-prop -> no delta, gamma, lr_layer_norm": not (
                dead_decolle or dead_eprop
            ),
            f"OTTT loss_lambda, {N_SAMPLES} samples -> 0 reachable": n_zero > 0,
            "learning-rate range of each table trainer -> the same, 1e-5 to 1e-1": all(
                (b["min"], b["max"]) == (1e-5, 1e-1) for b in lr.values()
            ),
            "TP default learning rate -> 1e-4": lr["tp"]["value"] == 1e-4,
            "weight_decay in any table trainer's search space -> absent": not wd,
            "config that sets lr_layer_norm for E-prop -> fails, naming the key": "lr_layer_norm"
            in error,
        },
    )
