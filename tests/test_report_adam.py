"""Report for FW7: every trainer defaults to Adam and changes weights only through optimizer.step(). CPU only, seconds.

Run with ``make test-adam``.

Seam: ``experiment._train_and_evaluate`` (synthetic loader, 2 epochs of 3 batches, T=5) for each of
the ten trainers, built from its default trainer YAML (``config/default/trainers``, tunable blocks
flattened to their ``value``). A global optimizer pre/post-step hook records every parameter of the
trainer between steps; any change outside a step is a direct write.
"""

import logging
import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

TRAINERS = ("bptt", "decolle", "eprop", "esd_rtrl", "etlp", "ostl", "osttp", "ottt", "stsf", "tp")
EPOCHS, T = 2, 5


def _trainer_cfg(name: str, **override) -> dict:
    from campaign.config_loader import load_default, normalize_optuna_attrs

    cfg = normalize_optuna_attrs(load_default("trainers", name))
    cfg.pop("supported_net_types", None)
    cfg.update(override)
    return cfg


def _spec(name: str, **override):
    from campaign.experiment_spec import ExperimentSpec

    model = {"name": "fc_snn", "in_shape": [20], "num_classes": 4, "hidden_sizes": [8]}
    if name == "eprop":
        model["name"] = "r_snn"
    if name == "tp":
        model["out_integrator"] = True
    return ExperimentSpec(
        name=f"{name}_adam",
        opt=False,
        trainer=_trainer_cfg(name, **override),
        model=model,
        dataset={"name": "synthetic", "T": T},
        runtime={"epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": 4, "neurobench": False,
                 "select_best_epoch": False},  # restoring best weights (FW9) is a write outside step()
    )


def _snapshot(tr):
    return [p.detach().clone() for p in tr.parameters()]


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _run(name: str, tmp_path, **override):
    """Train one cell; returns (trainer, optimizer steps seen, params changed outside a step, params moved)."""
    import experiment
    from campaign.results import save_experiment_metrics
    from trainers import TRAINER_REGISTRY
    from torch.optim.optimizer import (
        register_optimizer_step_post_hook,
        register_optimizer_step_pre_hook,
    )

    built, state = [], {"steps": 0, "outside": False, "last": None, "first": None}
    real = TRAINER_REGISTRY[name]

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            state["last"] = state["first"] = _snapshot(self)
            built.append(self)

    Spy.__name__ = real.__name__
    TRAINER_REGISTRY[name] = Spy

    def pre(opt, args, kwargs):
        tr = built[0]
        if opt is tr.optimizer and not _same(state["last"], _snapshot(tr)):
            state["outside"] = True

    def post(opt, args, kwargs):
        tr = built[0]
        if opt is tr.optimizer:
            state["steps"] += 1
            state["last"] = _snapshot(tr)

    h1, h2 = register_optimizer_step_pre_hook(pre), register_optimizer_step_post_hook(post)
    try:
        out = tmp_path / f"{name}_{'_'.join(map(str, override.values()))}"
        out.mkdir()
        log = logging.getLogger("test_adam")
        save_experiment_metrics(out, experiment._train_and_evaluate(_spec(name, **override), out, log))
    finally:
        h1.remove(), h2.remove()
        TRAINER_REGISTRY[name] = real
    tr = built[0]
    now = _snapshot(tr)
    if not _same(state["last"], now):  # a write after the last step
        state["outside"] = True
    return tr, state["steps"], state["outside"], not _same(state["first"], now)


def test_adam_report(synthetic_dataset, tmp_path):
    """Each trainer built from its defaults: Adam; weights move, and only inside optimizer.step().
    OTTT with ``optimizer: sgd`` is SGD with momentum 0.9; OSTL with ``use_optimizer: false`` still
    runs its hand-written SGD (no optimizer).
    Why it matters: the optimizer must not be confounded with the learning rule in the table.
    """
    seed(0)
    asked = "make test-adam\npytest tests/test_report_adam.py -s\nall ten trainers, default YAML, synthetic data, CPU"
    lines, checks = [], {}
    for name in TRAINERS:
        tr, steps, outside, moved = _run(name, tmp_path)
        opt = tr.optimizer
        lines.append(
            f"{name:9s} optimizer {type(opt).__name__:5s}  steps {steps:3d}  "
            f"weights moved {moved}  changed outside step {outside}"
        )
        checks[f"{name}: default optimizer is Adam"] = type(opt) is torch.optim.Adam
        checks[f"{name}: parameters change only through optimizer.step()"] = (
            steps > 0 and moved and not outside
        )

    tr, _, _, _ = _run("ottt", tmp_path, optimizer="sgd")
    sgd = tr.optimizer
    lines.append(
        f"ottt      optimizer: sgd -> {type(sgd).__name__} momentum {sgd.defaults.get('momentum')}"
    )
    checks["OTTT with optimizer: sgd in the config: SGD with momentum, as before"] = (
        type(sgd) is torch.optim.SGD and sgd.defaults["momentum"] == 0.9
    )
    tr, _, _, moved = _run("ostl", tmp_path, use_optimizer=False)
    lines.append(f"ostl      use_optimizer: false -> optimizer {tr.optimizer}  weights moved {moved}")
    checks["OSTL with use_optimizer: false: hand-written SGD, no optimizer, weights still move"] = (
        tr.optimizer is None and moved
    )

    show("adam default", asked, {"out": lines}, checks)
