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
# silently overwritten (seed: ``runtime.seed`` is the only seed). ``lr`` and ``pin_memory`` are NOT here: the framework only supplies a
# default, and the shipped trainer/dataset YAMLs set them.
FRAMEWORK_SUPPLIED = {
    "trainer": {"network", "batch_size", "seed"},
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
    if "seed" in key and block != "runtime":
        return msg + " The only seed is `runtime.seed`; the framework passes it to the trainer, dataset and Optuna sampler."
    return msg + (f" (did you mean `{close}`?)" if close else "")


def check_top_level(exp_name: str, exp_cfg: dict) -> list[str]:
    """Problems with the keys of one raw custom experiment (the top level)."""
    return [
        _problem(exp_name, "top level", k, EXPERIMENT_KEYS)
        for k in exp_cfg
        if k not in EXPERIMENT_KEYS
    ]


def _unknown_name(exp: str, block: str, name, registry) -> str:
    registered = sorted(registry)
    msg = (
        f"experiment '{exp}', {block}: unknown name '{name}'. "
        f"Registered names: {', '.join(registered)}."
    )
    close = difflib.get_close_matches(str(name), registered, n=3)
    return msg + (f" (closest: {', '.join(f'`{c}`' for c in close)})" if close else "")


def _value(v):
    """A tunable ``{value: x, ...}`` entry stands for ``x``."""
    return v.get("value") if isinstance(v, dict) and "value" in v else v


def check_names(exp: str, trainer, model, dataset) -> list[str]:
    """Unknown trainer/network/loader names (checked before defaults are loaded)."""
    trainers, networks, loaders = _registries()
    out = []
    for block, name, reg in (
        ("trainer", trainer, trainers),
        ("model", model, networks),
        ("dataset", dataset, loaders),
    ):
        if name not in reg and str(name).lower() not in reg:
            out.append(_unknown_name(exp, block, name, reg))
    return out


def _check_tp_head(spec: ExperimentSpec) -> list[str]:
    """TP on VGG9 needs the leaky-integrator head (out_integrator=True) sized for the TP pooling.

    A ``global_linear`` head, or a ``leaky_integrator`` head without ``use_tp_pool`` (the head is
    sized for the TP pooling, so the feature map does not fit), builds but cannot run: N9.
    """
    if spec.trainer.get("name") != "tp" or spec.model.get("name") != "vgg9":
        return []
    head = _value(spec.model.get("head_type"))
    pool = _value(spec.model.get("use_tp_pool", False))
    if head != "leaky_integrator":
        need = "head_type: leaky_integrator (TP needs out_integrator=True)"
        why = f"head_type is '{head}'"
    elif not pool:
        need = "use_tp_pool: true (the leaky_integrator head is sized for the TP pooling)"
        why = "use_tp_pool is false"
    else:
        return []
    return [
        f"experiment '{spec.name}', model: key 'head_type'/'use_tp_pool': {why}, but trainer tp "
        f"on vgg9 requires {need}. TP with this head is N9: it builds but is not runnable."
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
            problems.append(_unknown_name(spec.name, block, cfg.get("name"), registry))
            continue
        allowed = accepted_keys(
            component, f"{cfg['name']} ({block})"
        ) - FRAMEWORK_SUPPLIED.get(block, set())
        allowed |= METADATA_KEYS
        problems += [
            _problem(spec.name, block, k, allowed) for k in cfg if k not in allowed
        ]
    problems += _check_tp_head(spec)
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
