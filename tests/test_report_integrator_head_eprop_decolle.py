"""Report: E-prop and DECOLLE read the network's integrator head. CPU only, seconds.

Run with ``make test-integrator-head-eprop-decolle``.

Seam: ``experiment._train_and_evaluate`` (synthetic loader, 2 epochs of 3 batches, T=5) for each
trainer, with the trainer captured as it is built. E-prop's learning signal is read from the gradient
it hands to the optimizer (one update, at the last step); the trained trainer is then frozen
(learning rate 0) and its train-time prediction is compared with ``network.logits()`` and with
``campaign.training_loop.evaluate`` on the same batch.
"""

import logging
import math
import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, C, N_IN, EPOCHS = 5, 4, 4, 20, 2
OUT_BETA = 0.8  # far from e^(-1/30) = 0.967, E-prop's former own κ


def _spec(trainer: str, **extra):
    from campaign.experiment_spec import ExperimentSpec

    model = {
        "name": "r_snn" if trainer == "eprop" else "fc_snn",
        "in_shape": [N_IN],
        "num_classes": C,
        "hidden_sizes": [8],
        "out_beta": OUT_BETA,
    }
    return ExperimentSpec(
        name=f"integrator_head_{trainer}",
        opt=False,
        trainer={"name": trainer, "lr": 1e-3, **extra},
        model=model,
        dataset={"name": "synthetic", "T": T},
        runtime={"epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": B, "metrics": False},
    )


def _train(trainer: str, tmp_path, **extra):
    """Run one cell through the experiment; returns the trainer that was built."""
    import experiment
    from trainers import TRAINER_REGISTRY

    built = []
    real = TRAINER_REGISTRY[trainer]

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.grads, self.targets = [], []
            built.append(self)

        def _apply_grads(self, *g):
            self.grads.append([x.detach().clone() for x in g[:3]])
            return super()._apply_grads(*g)

        def train_sample(self, data, target):
            self.targets.append(target)
            return super().train_sample(data, target)

    Spy.__name__ = real.__name__
    TRAINER_REGISTRY[trainer] = Spy
    try:
        out = tmp_path / f"{trainer}_{len(list(tmp_path.iterdir()))}"
        out.mkdir()
        experiment._train_and_evaluate(_spec(trainer, **extra), out, logging.getLogger("integrator_head_eprop_decolle"))
    finally:
        TRAINER_REGISTRY[trainer] = real
    return built[0]


def _batch():
    g = torch.Generator().manual_seed(3)
    return (torch.rand(T, B, N_IN, generator=g) < 0.5).float(), torch.tensor([0, 1, 2, 3])


def _freeze(tr):
    tr.lr = 0.0
    if getattr(tr, "optimizer", None) is not None:
        for grp in tr.optimizer.param_groups:
            grp["lr"] = 0.0


def _owned_tensors(tr):
    """Attributes of the trainer holding tensors that are not the network's own parameters."""
    mine = {id(p) for p in tr.network.parameters()}
    found = []
    for name, v in vars(tr).items():
        if name == "network":
            continue
        if isinstance(v, torch.Tensor) and id(v) not in mine:
            found.append(name)
    return found


def test_integrator_head_eprop_decolle_report(synthetic_dataset, tmp_path):
    """E-prop owns no readout and uses κ = out_beta; DECOLLE predicts logits(); both agree with
    evaluate() on frozen weights.
    Why it matters: the table compares rules, so every trainer must be scored on the readout it trained.
    """
    from campaign.training_loop import evaluate

    seed(0)
    asked = (
        "make test-integrator-head-eprop-decolle\npytest tests/test_report_integrator_head_eprop_decolle.py -s\n"
        f"fc/rc network, integrator head out_beta={OUT_BETA}; T={T}, batch={B}, classes={C}"
    )
    lines, checks = [], {}
    data, target = _batch()

    # ── E-prop ────────────────────────────────────────────────────────────
    ep = _train("eprop", tmp_path)
    ep_owned = _owned_tensors(ep)
    ep_has_tau_out = hasattr(ep, "tau_out") or hasattr(ep, "_b_out")

    # one update at the last step, so the output-weight gradient is err^T · F_κ(z)
    ep = _train("eprop", tmp_path, update_last=True)
    net = ep.network
    zs = []
    hook = net.register_forward_hook(lambda m, i, o: zs.append(o[0][0].detach().clone()))
    ep.grads.clear()
    ep.train_sample(data, target)
    hook.remove()
    w_out_grad = ep.grads[-1][2]
    err = torch.softmax(net.logits(), dim=1) - torch.nn.functional.one_hot(target, C).float()

    def expected(kappa):
        tr = torch.zeros_like(zs[0])
        for z in zs:
            tr = kappa * tr + z
        return err.t() @ tr

    uses_head = torch.allclose(w_out_grad, expected(OUT_BETA), atol=1e-6)
    uses_old = torch.allclose(w_out_grad, expected(math.exp(-1 / 30)), atol=1e-6)
    lines.append(f"E-prop trainer-owned tensors  {ep_owned}; own readout attributes  {ep_has_tau_out}")
    lines.append(f"E-prop W_out gradient matches κ=out_beta={OUT_BETA}  {uses_head}; matches old κ  {uses_old}")
    checks["E-prop: readout parameters owned by the trainer -> none"] = not ep_owned and not ep_has_tau_out
    checks["E-prop: κ used by the learning signal -> equals the head's out_beta"] = uses_head and not uses_old

    # ── DECOLLE ───────────────────────────────────────────────────────────
    dc = _train("decolle", tmp_path)
    frozen = {}
    for name, tr in (("E-prop", ep), ("DECOLLE", dc)):
        _freeze(tr)
        tr.network.train()
        _, pred = tr.train_sample(data, target)
        logits = tr.network.logits()
        from networks.base_snn import BaseSNN

        want = BaseSNN.predictions(logits)
        train_acc = pred.view(-1).eq(target).float().mean().item()
        eval_acc = evaluate(tr.network, [(data, target)], torch.device("cpu"))["accuracy"]
        frozen[name] = (bool(torch.equal(pred.view(-1), want)), train_acc, eval_acc)
        lines.append(
            f"{name:8s} pred {pred.view(-1).tolist()}  logits() argmax {want.tolist()}  "
            f"train-time accuracy {train_acc:.3f}  evaluate() {eval_acc:.3f}"
        )
    checks["DECOLLE: prediction vs logits() -> identical"] = frozen["DECOLLE"][0]
    checks["E-prop and DECOLLE: train-time prediction vs evaluate(), frozen weights -> identical"] = all(
        same and abs(a - b) < 1e-9 for same, a, b in frozen.values()
    )
    show("integrator head: e-prop and decolle", asked, {"out": lines}, checks)
