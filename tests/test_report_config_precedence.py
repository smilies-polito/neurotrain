"""FW1: a value the user writes in an experiment config wins over the default model YAML,
including its trainer section. Run with ``make test-config-precedence``. CPU only, a few seconds.

Seam: campaign build (``from_custom`` / ``from_benchmarking`` -> ExperimentSpec).
"""

import json
from dataclasses import asdict
from pathlib import Path

from rich.table import Table

from progress import track
from show import seed, show

SNAPSHOT = Path(__file__).parent / "snapshots" / "benchmark_specs.json"
CONFIG = Path(__file__).resolve().parents[1] / "config"


def _exp(
    model_block: str,
    trainer="ottt",
    dataset="CIFAR10",
    extra_trainer="",
    extra_dataset="",
    opt=False,
):
    """One-experiment YAML text, VGG9, with ``model_block`` (already indented by 4) as the model body."""
    return f"""
    e:
      opt: {str(opt).lower()}
      trainer:
        name: {trainer}
{extra_trainer}
      model:
        name: vgg9
{model_block}
      dataset:
        name: {dataset}
{extra_dataset}
      runtime: {{epochs: 1, device: cpu, seed: 0}}
    """


def _model(tmp_campaign, model_block, **kw):
    return tmp_campaign(_exp(model_block, **kw))[0].model


# ── one behaviour per test ───────────────────────────────────────────────────


def test_default_section_beats_trainer_section(tmp_campaign):
    """User `model.default.scale_after_lif` beats the OTTT trainer section (2.74). This is M5."""
    m = _model(tmp_campaign, "        default: {scale_after_lif: 3.0}")
    assert m["scale_after_lif"] == 3.0, f"trainer section won: {m['scale_after_lif']}"


def test_flat_value_still_wins(tmp_campaign):
    """The same value written flat keeps winning (existing behaviour)."""
    m = _model(tmp_campaign, "        scale_after_lif: 3.0")
    assert m["scale_after_lif"] == 3.0


def test_dataset_section_applies_only_to_that_dataset(tmp_campaign):
    """`model.cifar10:` wins over the default YAML for CIFAR10 and is dropped for SVHN."""
    block = "        cifar10: {conv_gain: 2.5}"
    assert _model(tmp_campaign, block)["conv_gain"] == 2.5
    assert _model(tmp_campaign, block, dataset="SVHN")["conv_gain"] == 1.0


def test_trainer_section_applies_only_to_that_trainer(tmp_campaign):
    """`model.ottt:` wins over the default YAML for OTTT and is dropped for BPTT."""
    block = "        ottt: {conv_gain: 2.5}"
    assert _model(tmp_campaign, block)["conv_gain"] == 2.5
    assert _model(tmp_campaign, block, trainer="bptt")["conv_gain"] == 1.0


def test_section_of_another_trainer_is_ignored(tmp_campaign):
    """`model.tp:` has no effect on an OTTT run, and no `tp` key leaks into the model."""
    m = _model(tmp_campaign, "        tp: {conv_gain: 9.0}")
    assert m["conv_gain"] == 1.0 and "tp" not in m


def test_user_sections_resolve_in_default_dataset_trainer_order(tmp_campaign):
    """Same order as the defaults: the user's trainer section beats their dataset section beats their default."""
    m = _model(
        tmp_campaign,
        "        default: {conv_gain: 1.1}\n        cifar10: {conv_gain: 1.2}\n        ottt: {conv_gain: 1.3}",
    )
    assert m["conv_gain"] == 1.3


def test_user_tunable_replaces_frozen_trainer_value_as_written(tmp_campaign):
    """A user tunable beta replaces the frozen `{value, type: null}` of the trainer section, with no fields mixed in."""
    block = "        default:\n          beta: {value: 0.6, type: float, min: 0.4, max: 0.8}"
    m = _model(tmp_campaign, block, opt=True)
    assert m["beta"] == {"value": 0.6, "type": "float", "min": 0.4, "max": 0.8}


def test_user_tunable_without_bounds_does_not_inherit_default_bounds(tmp_campaign):
    """A user block replaces the default block whole: the default's min/max are not mixed in (BPTT default beta has min/max)."""
    m = _model(
        tmp_campaign, "        beta: {value: 0.7, type: null}", trainer="bptt", opt=True
    )
    assert m["beta"] == {"value": 0.7, "type": None}


def test_plain_value_freezes_a_default_tunable(tmp_campaign):
    """A plain user value replaces a tunable default, so the parameter is no longer searched."""
    m = _model(tmp_campaign, "        beta: 0.7", trainer="bptt", opt=True)
    assert m["beta"] == 0.7


def test_trainer_and_dataset_overrides_win(tmp_campaign):
    """User trainer and dataset values beat their defaults (already true, now covered)."""
    spec = tmp_campaign(
        _exp(
            "        scale_after_lif: 3.0",
            extra_trainer="        grad_clip: 0.5",
            extra_dataset="        num_workers: 1",
        )
    )[0]
    assert spec.trainer["grad_clip"] == 0.5 and spec.dataset["num_workers"] == 1


# ── benchmark mode is unchanged ──────────────────────────────────────────────


def test_benchmark_mode_matches_saved_snapshot(tmp_campaign):
    """Every `config/benchmarking` experiment resolves exactly as saved before FW1 (no user overrides there)."""
    from campaign.campaign_builder import from_benchmarking

    snap = json.loads(SNAPSHOT.read_text())
    for rel, expected in snap.items():
        got = [asdict(s) for s in from_benchmarking(CONFIG.parent / rel)]
        assert (
            json.loads(json.dumps(got)) == expected
        ), f"{rel} resolves differently from the snapshot"


# ── report ───────────────────────────────────────────────────────────────────


def test_config_precedence_report(tmp_campaign):
    seed(0)
    from campaign.campaign_builder import from_benchmarking, from_custom  # noqa: F401
    from campaign.config_loader import (
        load_default,
        resolve_model_for_trainer_and_dataset,
    )

    yaml_text = _exp(
        "        default: {scale_after_lif: 3.0, beta: 0.6}",
        extra_trainer="        grad_clip: 0.5",
    )
    asked = (
        "make test-config-precedence\nVGG9 + OTTT + CIFAR10, user model.default: {scale_after_lif: 3.0, beta: 0.6}\n"
        + yaml_text
    )

    default_yaml = load_default("models", "vgg9")
    trainer_resolved = resolve_model_for_trainer_and_dataset(
        default_yaml, "ottt", "cifar10"
    )
    spec = tmp_campaign(yaml_text)[0]
    flat = _model(tmp_campaign, "        scale_after_lif: 3.0")

    table = Table("key", "default", "trainer section", "user", "final")
    user = {"scale_after_lif": 3.0, "beta": 0.6}
    for key in ("scale_after_lif", "beta", "threshold"):
        table.add_row(
            key,
            str(default_yaml["default"].get(key)),
            str(default_yaml["ottt"].get(key)),
            str(user.get(key, "-")),
            str(spec.model.get(key)),
        )

    sections = {
        "dataset section applies only to its dataset": (
            _model(tmp_campaign, "        cifar10: {conv_gain: 2.5}")["conv_gain"]
            == 2.5
            and _model(
                tmp_campaign, "        cifar10: {conv_gain: 2.5}", dataset="SVHN"
            )["conv_gain"]
            == 1.0
        ),
        "trainer section applies only to its trainer": (
            _model(tmp_campaign, "        ottt: {conv_gain: 2.5}")["conv_gain"] == 2.5
            and _model(tmp_campaign, "        ottt: {conv_gain: 2.5}", trainer="bptt")[
                "conv_gain"
            ]
            == 1.0
        ),
        "other trainer's section ignored": _model(
            tmp_campaign, "        tp: {conv_gain: 9.0}"
        )["conv_gain"]
        == 1.0,
    }
    frozen = _model(
        tmp_campaign,
        "        default:\n          beta: {value: 0.6, type: float, min: 0.4, max: 0.8}",
        opt=True,
    )["beta"]
    overrides = tmp_campaign(
        _exp(
            "        scale_after_lif: 3.0",
            extra_trainer="        grad_clip: 0.5",
            extra_dataset="        num_workers: 1",
        )
    )[0]

    from campaign.campaign_builder import from_benchmarking as fb

    snap = json.loads(SNAPSHOT.read_text())
    total = sum(len(v) for v in snap.values())
    same = checked = 0
    for rel, expected in track(
        list(snap.items()), label="benchmark experiments", total=len(snap)
    ):
        got = json.loads(json.dumps([asdict(s) for s in fb(CONFIG.parent / rel)]))
        checked += len(expected)
        same += sum(1 for a, b in zip(got, expected) if a == b)

    show(
        "config precedence",
        asked,
        {
            "through (key . default . trainer section . user . final)": [table],
            "numbers": [
                f"benchmark-mode experiments checked {checked}/{total} . identical to snapshot {same}"
            ],
        },
        {
            "VGG9 + OTTT, user model.default.scale_after_lif = 3.0: final 3.0 (trainer section says 2.74)": (
                spec.model["scale_after_lif"] == 3.0
                and trainer_resolved["scale_after_lif"]["value"] == 2.74
            ),
            "same value written flat: final 3.0": flat["scale_after_lif"] == 3.0,
            "user model.cifar10 / model.ottt section: applies only when that dataset / trainer runs, and wins": sections[
                "dataset section applies only to its dataset"
            ]
            and sections["trainer section applies only to its trainer"],
            "user section for another trainer: ignored": sections[
                "other trainer's section ignored"
            ],
            "user tunable beta over a frozen trainer-section beta: final is the user's block, as written": frozen
            == {"value": 0.6, "type": "float", "min": 0.4, "max": 0.8},
            "user trainer and dataset overrides: win over their defaults": overrides.trainer[
                "grad_clip"
            ]
            == 0.5
            and overrides.dataset["num_workers"] == 1,
            "every benchmark-mode experiment, with progress bar: identical to the saved snapshot": checked
            == total
            == same,
        },
    )
