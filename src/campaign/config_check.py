"""
Unknown-key check for resolved experiment specs (FW2b).

Accepted keys are read from the signature of the registered callable (trainer class,
network class/factory, dataset loader), so there is no hand-kept allow-list to drift.
All bad keys of a campaign are collected and raised once, as a ConfigError.
"""

from __future__ import annotations

import difflib
import inspect

from campaign.experiment_spec import (
    EXPERIMENT_KEYS,
    METADATA_KEYS,
    OPTUNA_KEYS,
    RUNTIME_KEYS,
    ConfigError,
    ExperimentSpec,
)

# Arguments the framework passes itself, so a user value would clash (batch_size, network) or be
# silently overwritten (seed). ``lr`` and ``pin_memory`` are NOT here: the framework only supplies a
# default, and the shipped trainer/dataset YAMLs set them.
FRAMEWORK_SUPPLIED = {
    "trainer": {"network", "batch_size"},
    "dataset": {"batch_size", "seed"},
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


def _is_subsequence(short: str, long: str) -> bool:
    it = iter(long)
    return all(c in it for c in short)


def _closest(key: str, accepted: list[str]) -> str | None:
    """Best suggestion: a close spelling, else the longest accepted name whose letters appear in order
    in the key (``lerning_rate`` -> ``lr``)."""
    close = difflib.get_close_matches(key, accepted, n=1)
    if close:
        return close[0]
    abbreviations = [a for a in accepted if len(a) >= 2 and _is_subsequence(a, key)]
    return max(abbreviations, key=len) if abbreviations else None


def _problem(exp: str, block: str, key: str, accepted) -> str:
    accepted = sorted(accepted)
    msg = f"experiment '{exp}', {block}: unknown key '{key}'. Accepted keys: {', '.join(accepted)}."
    close = _closest(key, accepted)
    return msg + (f" (did you mean `{close}`?)" if close else "")


def check_top_level(exp_name: str, exp_cfg: dict) -> list[str]:
    """Problems with the keys of one raw custom experiment (the top level)."""
    return [
        _problem(exp_name, "top level", k, EXPERIMENT_KEYS)
        for k in exp_cfg
        if k not in EXPERIMENT_KEYS
    ]


def check_spec(spec: ExperimentSpec) -> list[str]:
    """Problems with the keys of one resolved spec. Empty when the spec is fine."""
    trainers, networks, loaders = _registries()
    problems: list[str] = []
    blocks = (
        ("trainer", spec.trainer, trainers),
        ("model", spec.model, networks),
        ("dataset", spec.dataset, loaders),
    )
    for block, cfg, registry in blocks:
        component = registry.get(cfg.get("name"))
        if component is None:
            continue  # unknown component names are reported when the experiment runs
        allowed = accepted_keys(
            component, f"{cfg['name']} ({block})"
        ) - FRAMEWORK_SUPPLIED.get(block, set())
        allowed |= METADATA_KEYS
        problems += [
            _problem(spec.name, block, k, allowed) for k in cfg if k not in allowed
        ]
    problems += [
        _problem(spec.name, "runtime", k, RUNTIME_KEYS)
        for k in spec.runtime
        if k not in RUNTIME_KEYS
    ]
    problems += [
        _problem(spec.name, "optuna", k, OPTUNA_KEYS)
        for k in spec.optuna
        if k not in OPTUNA_KEYS
    ]
    return problems


def raise_if_any(problems: list[str]) -> None:
    if problems:
        raise ConfigError(
            f"{len(problems)} bad config key(s):\n  - " + "\n  - ".join(problems)
        )
