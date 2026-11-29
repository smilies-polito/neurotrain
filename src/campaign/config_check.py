"""
Unknown-key check for resolved experiment specs (FW2b).

Accepted keys are read from the signature of the registered callable (trainer class,
network class/factory, dataset loader), so there is no hand-kept allow-list to drift.
All bad keys of a campaign are collected and raised once, as a ConfigError.
"""

from __future__ import annotations

import difflib
import inspect

from campaign.experiment_spec import ConfigError, ExperimentSpec

EXPERIMENT_KEYS = {"name", "opt", "optuna", "trainer", "model", "dataset", "runtime"}
# "progress" is set by run_exp_campaign.py; the *_version keys are written by save_experiment_config.
RUNTIME_KEYS = {
    "epochs", "batch_size", "device", "seed", "log_level", "neurobench", "progress",
    "lr_schedule", "select_best_epoch", "n_seeds",
    "snntorch_version", "tonic_version",
}
# The keys run_study reads.
OPTUNA_KEYS = {"n_trials", "n_startup_trials", "direction", "sampler", "pruner", "timeout", "storage"}
# Used by the framework itself; allowed in every component block.
METADATA_KEYS = {"name", "net_type", "supported_net_types", "algorithm_name"}
# Arguments the framework passes itself, so a user value would clash (batch_size, network) or be
# silently overwritten (seed: ``runtime.seed`` is the only seed). ``lr`` and ``pin_memory`` are NOT
# here: the framework only supplies a default, and the shipped trainer/dataset YAMLs set them.
FRAMEWORK_SUPPLIED = {
    "trainer": {"network", "batch_size", "seed"},
    "dataset": {"seed"},  # batch_size is the dataset YAML's own key (FW6)
}


class DeveloperError(RuntimeError):
    """A registered component cannot be checked (not a user config error)."""


def accepted_keys(component, label: str) -> set[str]:
    """Names of the keyword parameters of ``component``; raises if it takes ``**kwargs``."""
    params = inspect.signature(component).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        raise DeveloperError(
            f"component {label} has a non-strict signature (**kwargs): its config keys cannot be "
            "checked. Give it explicit parameters."
        )
    return {p.name for p in params if p.kind is not inspect.Parameter.VAR_POSITIONAL}


def _registries():
    # Imported lazily: the registries pull in torch and every component.
    from datasets import LOADER_REGISTRY
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    return TRAINER_REGISTRY, NETWORK_REGISTRY, LOADER_REGISTRY


def _letters_in_order(short: str, long: str) -> bool:
    it = iter(long)
    return all(c in it for c in short)


def _closest(key: str, accepted: list[str]) -> str | None:
    """Best suggestion: a close spelling, else the longest accepted name whose letters appear in
    order in the key (``lerning_rate`` -> ``lr``)."""
    close = difflib.get_close_matches(key, accepted, n=1)
    if close:
        return close[0]
    abbreviations = [a for a in accepted if len(a) >= 2 and _letters_in_order(a, key)]
    return max(abbreviations, key=len, default=None)


def _unknown_keys(exp: str, block: str, cfg: dict, allowed) -> list[str]:
    """One message per key of ``cfg`` that is not in ``allowed``."""
    allowed = sorted(allowed)
    out = []
    for key in cfg:
        if key in allowed:
            continue
        msg = f"experiment '{exp}', {block}: unknown key '{key}'. Accepted keys: {', '.join(allowed)}."
        close = _closest(key, allowed)
        if "seed" in key and block != "runtime":
            msg += " The only seed is `runtime.seed`; the framework passes it to the trainer, dataset and Optuna sampler."
        elif close:
            msg += f" (did you mean `{close}`?)"
        out.append(msg)
    return out


def check_top_level(exp_name: str, exp_cfg: dict) -> list[str]:
    """Problems with the keys of one raw custom experiment (the top level)."""
    return _unknown_keys(exp_name, "top level", exp_cfg, EXPERIMENT_KEYS)


def _value(v):
    """A tunable ``{value: x, ...}`` entry stands for ``x``."""
    return v.get("value") if isinstance(v, dict) and "value" in v else v


def check_names(exp: str, trainer, model, dataset) -> list[str]:
    """Unknown trainer/network/loader names (checked before defaults are loaded)."""
    out = []
    for block, name, reg in zip(("trainer", "model", "dataset"), (trainer, model, dataset), _registries()):
        if name not in reg and str(name).lower() not in reg:
            registered = sorted(reg)
            close = difflib.get_close_matches(str(name), registered, n=3)
            out.append(
                f"experiment '{exp}', {block}: unknown name '{name}'. "
                f"Registered names: {', '.join(registered)}."
                + (f" (closest: {', '.join(f'`{c}`' for c in close)})" if close else "")
            )
    return out


def _check_tp_head(spec: ExperimentSpec) -> list[str]:
    """TP on VGG9 needs the leaky-integrator head sized for the TP pooling (N9 otherwise)."""
    if spec.trainer.get("name") != "tp" or spec.model.get("name") != "vgg9":
        return []
    head = _value(spec.model.get("head_type"))
    pool = _value(spec.model.get("use_tp_pool", False))
    if head == "leaky_integrator" and pool:
        return []
    return [
        f"experiment '{spec.name}', model: key 'head_type'/'use_tp_pool': head_type is '{head}', "
        f"use_tp_pool is {pool}, but trainer tp on vgg9 requires head_type: leaky_integrator "
        "(TP needs the integrator head) and use_tp_pool: true (the head is sized for the TP "
        "pooling). TP with this head is N9: it builds but is not runnable."
    ]


def _check_update_schedule(spec: ExperimentSpec) -> list[str]:
    """FW8: ``update_schedule`` must be a known value and one the trainer can do."""
    from trainers import BaseTrainer, TRAINER_REGISTRY

    value = _value(spec.trainer.get("update_schedule"))
    if value is None:
        return []
    name = spec.trainer["name"].lower()
    where = f"experiment '{spec.name}', trainer: key 'update_schedule'"
    if value not in BaseTrainer.VALID_SCHEDULES:
        return [
            f"{where}: unknown value {value!r}. Valid values: {', '.join(BaseTrainer.VALID_SCHEDULES)}."
        ]
    can = TRAINER_REGISTRY[name].SCHEDULES
    # Trainers whose schedule follows one of their own flags expose a property: the
    # constructor checks those (still at build time).
    if isinstance(can, tuple) and value not in can:
        return [
            f"{where}: trainer '{name}' cannot do update_schedule '{value}' (it can do: "
            f"{', '.join(can)}). No silent fallback."
        ]
    return []


def _check_neuron(spec: ExperimentSpec) -> list[str]:
    """R1.2: the network's hidden neuron must be one the trainer declares in ``NEURONS``."""
    from trainers import TRAINER_REGISTRY
    from trainers.base_trainer import neuron_problem

    reason = neuron_problem(TRAINER_REGISTRY[spec.trainer["name"].lower()], _value(spec.model.get("neuron", "lif")))
    return [] if reason is None else [
        f"experiment '{spec.name}', model: key 'neuron': unsupported combination (N/S): {reason}."
    ]


def check_spec(spec: ExperimentSpec) -> list[str]:
    """Problems with the keys of one resolved spec. Empty when the spec is fine."""
    names = check_names(spec.name, spec.trainer.get("name"), spec.model.get("name"), spec.dataset.get("name"))
    if names:
        return names
    problems: list[str] = []
    for block, cfg, registry in zip(
        ("trainer", "model", "dataset"), (spec.trainer, spec.model, spec.dataset), _registries()
    ):
        allowed = accepted_keys(registry[cfg["name"].lower()], f"{cfg['name']} ({block})")
        allowed = (allowed - FRAMEWORK_SUPPLIED.get(block, set())) | METADATA_KEYS
        problems += _unknown_keys(spec.name, block, cfg, allowed)
    return (
        problems
        + _check_tp_head(spec)
        + _check_update_schedule(spec)
        + _check_neuron(spec)
        + _unknown_keys(spec.name, "runtime", spec.runtime, RUNTIME_KEYS)
        + _unknown_keys(spec.name, "optuna", spec.optuna, OPTUNA_KEYS)
    )


def raise_if_any(problems: list[str]) -> None:
    if problems:
        raise ConfigError(
            f"{len(problems)} bad config key(s):\n  - " + "\n  - ".join(problems)
        )
