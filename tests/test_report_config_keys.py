"""FW2b: an unknown or misplaced config key fails when the campaign is built. Run with
``make test-config-keys``. CPU only, no dataset download, a few seconds.

Seam: campaign build (``from_custom`` / ``from_benchmarking`` -> ExperimentSpec, or ``ConfigError``).
The accepted keys are read from the signatures of the registered trainer, network and loader.
"""

import tempfile
from pathlib import Path

import pytest
import yaml

from progress import track
from show import seed, show

CONFIG = Path(__file__).resolve().parents[1] / "config"


def _exp(
    name="e",
    trainer="bptt",
    model="fc_snn",
    dataset="MNIST",
    trainer_extra="",
    model_extra="",
    dataset_extra="",
    top_extra="",
    runtime="{epochs: 1, device: cpu, seed: 0}",
):
    """One-experiment YAML text. The ``*_extra`` strings are lines already indented by 8."""
    return f"""
    {name}:
      trainer:
        name: {trainer}
{trainer_extra}
      model:
        name: {model}
{model_extra}
      dataset:
        name: {dataset}
{dataset_extra}
      runtime: {runtime}
{top_extra}
    """


def _error(tmp_campaign, text):
    from campaign.experiment_spec import ConfigError

    with pytest.raises(ConfigError) as info:
        tmp_campaign(text)
    return str(info.value)


# ── one behaviour per test ───────────────────────────────────────────────────


def test_trainer_typo_names_experiment_block_key_and_suggestion(tmp_campaign):
    """`lerning_rate` on a trainer: the error names the experiment, block `trainer`, the key and `lr`."""
    msg = _error(
        tmp_campaign, _exp(name="my_exp", trainer_extra="        lerning_rate: 0.1")
    )
    assert "my_exp" in msg and "trainer" in msg and "lerning_rate" in msg
    assert "did you mean `lr`?" in msg


def test_model_typo_on_vgg9_is_caught(tmp_campaign):
    """VGG9 used to swallow every unknown key; now `surogate_kind` suggests `surrogate_kind`."""
    msg = _error(
        tmp_campaign,
        _exp(
            trainer="ottt",
            model="vgg9",
            dataset="CIFAR10",
            model_extra="        surogate_kind: atan",
        ),
    )
    assert (
        "model" in msg
        and "surogate_kind" in msg
        and "did you mean `surrogate_kind`?" in msg
    )


def test_dataset_typo_names_the_dataset_block(tmp_campaign):
    """A misspelt loader option is reported under block `dataset`."""
    msg = _error(tmp_campaign, _exp(dataset_extra="        num_worker: 2"))
    assert "dataset" in msg and "num_worker" in msg and "num_workers" in msg


@pytest.mark.parametrize("tunable", [False, True], ids=["plain", "tunable"])
def test_stsf_loss_type_is_rejected(tmp_campaign, tunable):
    """STSF has no `loss_type`: a plain or a tunable value would be a dead HPO dimension."""
    extra = (
        "        loss_type: {value: ce_rate, type: categorical, list: [ce_rate, ce_count]}"
        if tunable
        else "        loss_type: ce_rate"
    )
    msg = _error(tmp_campaign, _exp(trainer="stsf", trainer_extra=extra))
    assert "loss_type" in msg and "trainer" in msg


def test_top_level_epochs_is_rejected(tmp_campaign):
    """`epochs` written beside `runtime` instead of inside it: the error names the top level."""
    msg = _error(tmp_campaign, _exp(top_extra="      epochs: 5"))
    assert "top level" in msg and "epochs" in msg


def test_unknown_runtime_and_optuna_keys_are_rejected(tmp_campaign):
    """Fixed known sets for `runtime` and `optuna`."""
    msg = _error(
        tmp_campaign,
        _exp(
            runtime="{epochz: 1, device: cpu}", top_extra="      optuna: {n_trial: 3}"
        ),
    )
    assert "epochz" in msg and "n_trial" in msg and "did you mean `epochs`?" in msg


def test_saved_runtime_keys_stay_loadable(tmp_campaign):
    """save_experiment_config adds library versions to `runtime`; a saved config must load again."""
    specs = tmp_campaign(
        _exp(runtime="{epochs: 1, snntorch_version: '0.9.4', tonic_version: '1.6.0'}")
    )
    assert len(specs) == 1


def test_all_bad_keys_of_a_campaign_come_in_one_error(tmp_campaign):
    """Three bad keys in two experiments: one error lists all three (fix the YAML in one pass)."""
    text = _exp(
        name="a",
        trainer_extra="        lerning_rate: 0.1",
        model_extra="        hidden_size: [8]",
    ) + _exp(name="b", dataset_extra="        num_worker: 2")
    msg = _error(tmp_campaign, text)
    assert all(k in msg for k in ("lerning_rate", "hidden_size", "num_worker")), msg
    assert "'a'" in msg and "'b'" in msg


def test_metadata_and_framework_keys_stay_allowed(tmp_campaign):
    """Metadata keys and framework-supplied arguments are not reported."""
    specs = tmp_campaign(
        _exp(
            trainer_extra="        lr: 0.001\n        algorithm_name: bptt",
            dataset_extra="        pin_memory: false",
        )
    )
    assert specs


@pytest.mark.parametrize(
    "block,key",
    [
        ("trainer", "batch_size"),
        ("trainer", "network"),
        ("trainer", "seed"),
        ("trainer", "feedback_seed"),
        ("dataset", "seed"),
    ],
)
def test_framework_supplied_args_are_rejected(tmp_campaign, block, key):
    """`runtime` owns the seed and the framework passes the trainer batch size (the dataset block owns batch_size, FW6); the framework builds the network: a user value would clash or be ignored."""
    msg = _error(tmp_campaign, _exp(**{f"{block}_extra": f"        {key}: 1"}))
    assert block in msg and key in msg


def test_seed_is_rejected_everywhere_but_runtime_with_a_pointer(tmp_campaign):
    """A seed in trainer, dataset or optuna says to use `runtime.seed`; `lr` and `pin_memory` stay allowed."""
    for extra in (
        {"trainer_extra": "        seed: 1"},
        {"dataset_extra": "        seed: 1"},
        {"top_extra": "      optuna: {seed: 1}"},
    ):
        msg = _error(tmp_campaign, _exp(**extra))
        assert "runtime.seed" in msg, extra


def test_every_trainer_declares_the_shared_contract():
    """network, lr, batch_size and seed are explicit parameters on every registered trainer (spec story 25)."""
    from campaign.config_check import accepted_keys
    from trainers import TRAINER_REGISTRY

    for name, cls in TRAINER_REGISTRY.items():
        assert {"network", "lr", "batch_size", "seed"} <= accepted_keys(cls, name), name


def test_benchmarking_mode_goes_through_the_check(tmp_campaign):
    """The benchmarking entry point also rejects a bad `runtime` key."""
    from campaign.experiment_spec import ConfigError

    with pytest.raises(ConfigError, match="epochz"):
        tmp_campaign(
            "trainers: [bptt]\nmodels: [fc_snn]\ndatasets: [MNIST]\nruntime: {epochz: 1}\n",
            mode="benchmarking",
        )


def test_tp_with_global_linear_vgg9_head_is_rejected(tmp_campaign):
    """TP needs the leaky-integrator head (the always-on integrator head); global_linear is N9, not runnable."""
    msg = _error(
        tmp_campaign,
        _exp(
            name="tp_gl",
            trainer="tp",
            model="vgg9",
            dataset="CIFAR10",
            model_extra="        head_type: global_linear",
        ),
    )
    assert "tp_gl" in msg and "model" in msg and "head_type" in msg
    assert "global_linear" in msg and "leaky_integrator" in msg and "N9" in msg


def test_tp_with_leaky_integrator_vgg9_head_builds(tmp_campaign):
    tmp_campaign(
        _exp(
            trainer="tp",
            model="vgg9",
            dataset="CIFAR10",
            model_extra="        head_type: leaky_integrator",
        )
    )


def test_archived_tp_vgg9v1_configs_trip_the_guard():
    """Their v1 overrides resolve to a global_linear head, so they no longer build."""
    from campaign.campaign_builder import from_custom
    from campaign.experiment_spec import ConfigError

    files = sorted((CONFIG / "archive").rglob("tp_vgg9v1_*.yaml"))
    assert files
    for f in files:
        with pytest.raises(ConfigError, match="N9"):
            from_custom(f)


@pytest.mark.parametrize(
    "kwargs,block,bad",
    [
        (dict(trainer="bpttt"), "trainer", "bpttt"),
        (dict(model="fc_snnn"), "model", "fc_snnn"),
        (dict(dataset="MNISTT"), "dataset", "MNISTT"),
    ],
)
def test_unknown_component_name_is_an_error(tmp_campaign, kwargs, block, bad):
    """A misspelt trainer/network/loader name used to be skipped silently until run time."""
    msg = _error(tmp_campaign, _exp(name="my_exp", **kwargs))
    assert "my_exp" in msg and block in msg and bad in msg
    assert "did you mean" in msg or "Registered" in msg


def test_component_with_kwargs_is_a_developer_error():
    """A component whose signature takes `**kwargs` can't be checked: raise, never skip."""
    from campaign.config_check import DeveloperError, accepted_keys

    def sloppy(a, **kwargs):
        pass

    with pytest.raises(DeveloperError, match="non-strict signature"):
        accepted_keys(sloppy, "sloppy")


# ── report: every shipped config ─────────────────────────────────────────────


def _shipped():
    """(path, mode) for every config the sweep sees: anything under config/ except default/ and archive/,
    and the runnable examples in examples/."""
    out = []
    for p in sorted(CONFIG.rglob("*.yaml")) + sorted((CONFIG.parent / "examples").glob("*.yaml")):
        if p.is_relative_to(CONFIG) and p.relative_to(CONFIG).parts[0] in ("default", "archive"):
            continue
        data = yaml.safe_load(p.read_text()) or {}
        out.append(
            (
                p,
                (
                    "benchmarking"
                    if {"trainers", "models", "datasets"} & set(data)
                    else "custom"
                ),
            )
        )
    return out


def test_every_shipped_config_builds():
    """Every shipped config builds, and the all-defaults benchmark does too (catches dead keys in
    `config/default/`). Why it matters: a typo-check that rejects the shipped configs is useless.
    """
    from campaign.campaign_builder import from_benchmarking, from_custom

    seed(0)
    configs = _shipped()
    n_files, n_specs = 0, 0
    for path, mode in track(configs, label="shipped configs"):
        specs = (from_benchmarking if mode == "benchmarking" else from_custom)(path)
        n_files += 1
        n_specs += len(specs)

    with tempfile.TemporaryDirectory() as d:
        everything = Path(d) / "all.yaml"
        everything.write_text(
            "trainers: []\nmodels: []\ndatasets: []\nruntime: {device: cpu}\n"
        )
        n_defaults = len(from_benchmarking(everything))

    archived = (
        sorted((CONFIG / "archive").rglob("*.yaml"))
        if (CONFIG / "archive").exists()
        else []
    )
    show(
        "config keys",
        "make test-config-keys\npytest tests/test_report_config_keys.py -s",
        {
            "numbers": [
                f"configs checked: {n_files} files -> {n_specs} specs",
                f"all default YAMLs (benchmark of everything): {n_defaults} specs",
                f"archived configs skipped by the sweep: {len(archived)}",
            ]
        },
        {
            f"every shipped config builds ({n_files} files checked)": n_files > 0,
            f"all default YAMLs build together ({n_defaults} specs)": n_defaults > 0,
            "archived configs are not part of the sweep": all(
                "archive" not in str(p) for p, _ in configs
            ),
        },
    )
