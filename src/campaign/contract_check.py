#!/usr/bin/env python3
"""
Contract self-check (R1.5, R2.4): does a trainer, network or dataloader meet the NeuroTrain contract?

Run it after registering a new component, before launching an experiment:

    python3 src/campaign/contract_check.py --trainer my_trainer
    python3 src/campaign/contract_check.py --model my_net --dataset my_data --load
    python3 src/campaign/contract_check.py            # every registered component

Checks, for each component:
  trainer  registered; subclass of BaseTrainer; default YAML with supported_net_types; explicit constructor
           arguments (no **kwargs) including network, lr, batch_size, seed, update_schedule; every default YAML
           key is a constructor argument; SCHEDULES has "batch", NEURONS has "lif"; on a tiny network of each
           supported type (fc_snn, r_snn, conv_snn), train_sample on a random time-major batch returns a finite
           scalar loss and per-sample predictions, counts an update and changes the weights.
  model    registered; subclass of BaseSNN; default YAML with net_type; explicit constructor arguments; every
           default YAML key is a constructor argument; built from its YAML, forward of one step returns
           (spikes, membranes) with the readout membrane [B, num_classes], and logits() returns it.
  dataset  registered; default YAML with supported_net_types; explicit loader arguments including batch_size, T
           and seed; every default YAML key is a loader argument. With --load (needs the data): returns
           train/validation/test loaders with time-major [T, B, ...] batches and [B] targets.
Exit status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from campaign.config_check import METADATA_KEYS, DeveloperError, accepted_keys  # noqa: E402
from campaign.config_loader import load_default, normalize_optuna_attrs, resolve_model_for_dataset  # noqa: E402

T, B, C = 4, 4, 3
# One tiny network per net type, to run a trainer's train_sample in seconds on CPU.
TINY = {
    "fc": ("fc_snn", dict(in_shape=(20,), num_classes=C, hidden_sizes=[8])),
    "rec": ("r_snn", dict(in_shape=(20,), num_classes=C, hidden_sizes=[8])),
    "conv": ("conv_snn", dict(in_shape=(1, 8, 8), num_classes=C, channels=[4], kernel_sizes=[3],
                              pool_sizes=[2], paddings=[1])),
}
TRAINER_ARGS = {"network", "lr", "batch_size", "seed", "update_schedule"}
LOADER_ARGS = {"batch_size", "T", "seed"}


def main(argv=None) -> int:
    from datasets import LOADER_REGISTRY
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--trainer", action="append", default=[], help="trainer to check (repeatable)")
    p.add_argument("--model", action="append", default=[], help="network to check (repeatable)")
    p.add_argument("--dataset", action="append", default=[], help="dataloader to check (repeatable)")
    p.add_argument("--load", action="store_true", help="also build the dataset's loaders (needs the data)")
    args = p.parse_args(argv)
    every = not (args.trainer or args.model or args.dataset)

    results = (
        [("trainer", n, check_trainer(n)) for n in (sorted(TRAINER_REGISTRY) if every else args.trainer)]
        + [("model", n, check_model(n)) for n in (sorted(NETWORK_REGISTRY) if every else args.model)]
        + [("dataset", n, check_dataset(n, args.load)) for n in (sorted(LOADER_REGISTRY) if every else args.dataset)]
    )
    for kind, name, problems in results:
        print(f"{'PASS' if not problems else 'FAIL'} {kind} {name}")
        for problem in problems:
            print(f"     - {problem}")
    failed = sum(1 for *_, problems in results if problems)
    print(f"\n{len(results) - failed}/{len(results)} components meet the contract.")
    return 1 if failed else 0


def check_trainer(name: str) -> list[str]:
    from trainers import TRAINER_REGISTRY, BaseTrainer

    if name not in TRAINER_REGISTRY:
        return [f"not in TRAINER_REGISTRY (src/trainers/__init__.py); registered: {', '.join(sorted(TRAINER_REGISTRY))}"]
    cls = TRAINER_REGISTRY[name]
    problems = [] if issubclass(cls, BaseTrainer) else ["does not derive from BaseTrainer"]
    cfg, more = _default("trainers", name)
    problems += more
    keys, more = _keys(cls, name)
    problems += more
    problems += [f"constructor lacks the shared argument '{a}'" for a in sorted(TRAINER_ARGS - keys) if keys]
    problems += _yaml_keys(cfg, keys, "config/default/trainers")
    types = cfg.get("supported_net_types") or []
    if cfg and not types:
        problems.append("default YAML declares no supported_net_types")
    if "batch" not in cls.SCHEDULES:
        problems.append(f"SCHEDULES {cls.SCHEDULES} lacks 'batch' (the default update schedule)")
    if "lif" not in cls.NEURONS:
        problems.append(f"NEURONS {cls.NEURONS} lacks 'lif'")
    if problems:
        return problems
    for net_type in [t for t in types if t in TINY]:
        problems += [f"on {TINY[net_type][0]}: {p}" for p in _train_once(cls, cfg, net_type)]
    return problems


def _train_once(cls, cfg: dict, net_type: str) -> list[str]:
    """Build the trainer on a tiny network and run train_sample on one random batch."""
    from networks import NETWORK_REGISTRY

    torch.manual_seed(0)
    model, args = TINY[net_type]
    network = NETWORK_REGISTRY[model](**args)
    with torch.no_grad():  # a tiny random network is nearly silent; scale so spikes (and gradients) exist
        for w in network.parameters():
            w.mul_(3.0)
    trainer_cfg = {k: v for k, v in normalize_optuna_attrs(cfg).items() if k not in METADATA_KEYS and v is not None}
    lr = trainer_cfg.pop("lr", 1e-3)
    trainer = cls(network=network, lr=lr, batch_size=B, seed=0, **trainer_cfg)
    before = [w.detach().clone() for w in network.parameters()]
    data = (torch.rand(T, B, *args["in_shape"]) < 0.4).float()
    loss, preds = trainer.train_sample(data, torch.randint(0, C, (B,)))
    problems = []
    if not (torch.is_tensor(loss) and loss.numel() == 1 and torch.isfinite(loss).all()):
        problems.append(f"train_sample's loss is not a finite scalar tensor: {loss!r}")
    if not (torch.is_tensor(preds) and preds.shape[0] == B):
        problems.append(f"train_sample's predictions do not have one row per sample: {getattr(preds, 'shape', preds)}")
    if trainer.update_count < 1:
        problems.append("update_count did not grow (call self._count_update() once per optimizer step)")
    if all(torch.equal(b, w.detach()) for b, w in zip(before, network.parameters())):
        problems.append("no weight changed after train_sample")
    trainer.reset()
    return problems


def check_model(name: str) -> list[str]:
    from networks import NETWORK_REGISTRY
    from networks.base_snn import BaseSNN

    if name not in NETWORK_REGISTRY:
        return [f"not in NETWORK_REGISTRY (src/networks/__init__.py); registered: {', '.join(sorted(NETWORK_REGISTRY))}"]
    factory = NETWORK_REGISTRY[name]
    raw, problems = _default("models", name)
    keys, more = _keys(factory, name)
    problems += more
    cfg = resolve_model_for_dataset(raw, "") if raw else {}
    if raw and not cfg.get("net_type"):
        problems.append("default YAML declares no net_type in its default: section")
    problems += _yaml_keys(cfg, keys, "config/default/models")
    if problems:
        return problems
    built = {k: v for k, v in normalize_optuna_attrs(cfg).items() if k not in METADATA_KEYS and v is not None}
    network = factory(**built)
    if not isinstance(network, BaseSNN):
        return ["does not derive from BaseSNN"]
    shape = built.get("in_shape") or built.get("input_shape")
    n_classes = network.n_classes
    network.reset()
    spikes, mems = network(torch.rand(2, *shape))
    if not (isinstance(spikes, (list, tuple)) and isinstance(mems, (list, tuple))):
        return ["forward must return (spikes, membranes), two lists with one entry per layer"]
    if tuple(mems[-1].shape) != (2, n_classes):
        problems.append(f"readout membrane mems[-1] is {tuple(mems[-1].shape)}, expected (2, {n_classes})")
    elif not torch.equal(network.logits(), mems[-1]):
        problems.append("logits() is not the readout membrane of the last step")
    network.reset()
    return problems


def check_dataset(name: str, load: bool = False) -> list[str]:
    from datasets import LOADER_REGISTRY

    if name not in LOADER_REGISTRY:
        return [f"not in LOADER_REGISTRY (src/datasets/__init__.py); registered: {', '.join(sorted(LOADER_REGISTRY))}"]
    loader = LOADER_REGISTRY[name]
    cfg, problems = _default("datasets", name)
    keys, more = _keys(loader, name)
    problems += more
    problems += [f"loader lacks the argument '{a}'" for a in sorted(LOADER_ARGS - keys) if keys]
    problems += _yaml_keys(cfg, keys - {"seed"}, "config/default/datasets")
    if cfg and not cfg.get("supported_net_types"):
        problems.append("default YAML declares no supported_net_types (the network types its inputs feed)")
    if problems or not load:
        return problems
    built = {k: v for k, v in normalize_optuna_attrs(cfg).items()
             if k not in METADATA_KEYS and k != "batch_size" and v is not None}
    splits = loader(batch_size=2, seed=0, **built)
    if len(splits) != 3:
        return [f"loader returns {len(splits)} loaders, expected (train, validation, test)"]
    for split, dl in zip(("train", "validation", "test"), splits):
        data, target = next(iter(dl))
        if data.shape[0] != built["T"] and built.get("binning", "n_time_bins") == "n_time_bins":
            problems.append(f"{split}: batch is {tuple(data.shape)}, expected time-major [T = {built['T']}, B, ...]")
        if target.shape != (data.shape[1],):
            problems.append(f"{split}: targets are {tuple(target.shape)}, expected [B] = [{data.shape[1]}]")
    return problems


def _default(kind: str, name: str) -> tuple[dict, list[str]]:
    try:
        return load_default(kind, name), []
    except FileNotFoundError:
        return {}, [f"no default YAML config/default/{kind}/{name}.yaml"]


def _keys(component, name: str) -> tuple[set[str], list[str]]:
    try:
        return accepted_keys(component, name), []
    except DeveloperError as e:
        return set(), [str(e)]


def _yaml_keys(cfg: dict, keys: set[str], where: str) -> list[str]:
    if not keys:
        return []
    return [f"{where} key '{k}' is not a constructor argument" for k in cfg if k not in keys | METADATA_KEYS]


if __name__ == "__main__":
    sys.exit(main())
