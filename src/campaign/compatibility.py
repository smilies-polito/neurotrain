"""
Compatibility matrix for (trainer, model, dataset) triples.

This is the single source of truth for which combinations are valid.
Rules live in the YAML config files:
  - trainers/*.yaml  →  supported_net_types: [fc, recurrent, conv, ...]
  - models/*.yaml    →  net_type: fc | recurrent | conv | ...  (in the default: section)
  - datasets/*.yaml  →  supported_net_types: [fc, recurrent, conv, ...]

A triple is valid when the model's net_type is listed in both the trainer's
and the dataset's supported_net_types. If any of these fields is absent the
combination is allowed (backwards-compatible with unconfigured components).
``incompatibility`` says which declared requirement a triple does not meet.
The neuron model, a setting of the network, is checked per experiment in
campaign/config_check.py against the trainer's ``NEURONS``.
"""

from functools import lru_cache

from campaign.config_loader import load_default, resolve_model_for_dataset


@lru_cache(maxsize=None)
def _load(kind: str, name: str) -> dict:
    """Load a default config, returning an empty dict if the file is missing."""
    try:
        return load_default(kind, name)
    except FileNotFoundError:
        return {}


def incompatibility(trainer: str, model: str, dataset: str) -> str | None:
    """
    Why the (trainer, model, dataset) triple cannot run, or None if it can.

    The reason names the declared requirement that is not met, e.g. "trainer 'eprop' supports
    net types [rec]; model 'conv_snn' is 'conv'". A component whose field is unset is not checked.
    """
    trainer_cfg = _load("trainers", trainer.lower())
    model_raw   = _load("models",   model.lower())
    dataset_cfg = _load("datasets", dataset.lower())

    # Resolve the model's default section (ignores dataset-specific overrides)
    model_cfg = resolve_model_for_dataset(model_raw, "")

    model_type    = model_cfg.get("net_type", "").lower()
    trainer_types = sorted(t.lower() for t in trainer_cfg.get("supported_net_types", []))
    dataset_types = sorted(t.lower() for t in dataset_cfg.get("supported_net_types", []))

    # If any field is unset, skip the check for that component (allow the combo)
    if not model_type or not trainer_types or not dataset_types:
        return None
    if model_type not in trainer_types:
        return (f"trainer '{trainer.lower()}' supports net types [{', '.join(trainer_types)}]; "
                f"model '{model.lower()}' is '{model_type}'")
    if model_type not in dataset_types:
        return (f"dataset '{dataset.lower()}' feeds net types [{', '.join(dataset_types)}]; "
                f"model '{model.lower()}' is '{model_type}'")
    return None


def is_valid(trainer: str, model: str, dataset: str) -> bool:
    """True if the (trainer, model, dataset) triple is compatible (see ``incompatibility``)."""
    return incompatibility(trainer, model, dataset) is None


def filter_combinations(
    trainers: list[str],
    models: list[str],
    datasets: list[str],
) -> list[tuple[str, str, str]]:
    """
    Return all valid (trainer, model, dataset) triples from the cartesian product.

    Invalid combinations are skipped here; ``skipped_combinations`` gives them with their reasons.
    """
    return [(t, m, d) for t in trainers for m in models for d in datasets if is_valid(t, m, d)]


def skipped_combinations(
    trainers: list[str],
    models: list[str],
    datasets: list[str],
) -> list[tuple[str, str, str, str]]:
    """Return all invalid triples as (trainer, model, dataset, reason)."""
    out = []
    for t in trainers:
        for m in models:
            for d in datasets:
                reason = incompatibility(t, m, d)
                if reason is not None:
                    out.append((t, m, d, reason))
    return out
