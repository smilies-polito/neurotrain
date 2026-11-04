"""Report for NET1b: BPTT, OTTT and TP predict from ``network.logits()`` while training, so the
accuracy they log is computed exactly like ``evaluate()``. Loss timing is unchanged. CPU only, seconds.

Run with ``make test-net1-trainers``.

Seam: ``experiment._train_and_evaluate`` (synthetic loader whose train and test batches are the
same, 1 epoch, T = 5), read back through ``metrics.json``. With lr = 0 the weights are frozen, so the
train-time predictions and losses can be compared with an independent forward pass of the same net.
"""

import logging
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, N_BATCHES, C = 5, 6, 3, 4
TRAINERS = ("bptt", "ottt", "tp")
LOSS_TIMING = {"bptt": "last step", "ottt": "every step (mean over T)", "tp": "last step"}


def _batches():
    g = torch.Generator().manual_seed(1)
    return [
        ((torch.rand(T, B, 20, generator=g) < 0.4).float(), torch.randint(0, C, (B,), generator=g))
        for _ in range(N_BATCHES)
    ]


def _same_loader():
    """Registry-style loader whose train, validation and test batches are the same ones."""
    data = _batches()
    return lambda batch_size=B, T=T, **_kw: (data, data, data)


def _spec(trainer: str, lr: float, head: str):
    from campaign.experiment_spec import ExperimentSpec

    model = {"name": "fc_snn", "in_shape": [20], "num_classes": C, "hidden_sizes": [16]}
    if head == "integrator":
        model["out_integrator"] = True
    return ExperimentSpec(
        name=f"{trainer}_{head}",
        opt=False,
        trainer={"name": trainer, "lr": lr},
        model=model,
        dataset={"name": "synthetic", "T": T},
        runtime={"epochs": 1, "device": "cpu", "seed": 7, "batch_size": B, "neurobench": False},
    )


def _run(trainer: str, lr: float, head: str, tmp_path):
    """One 1-epoch cell. Returns (metrics read back, trainer instance, train-time (loss, pred) per batch,
    parameters before training)."""
    import experiment
    from campaign.results import load_experiment_metrics, save_experiment_metrics
    from datasets import LOADER_REGISTRY
    from trainers import TRAINER_REGISTRY

    built, calls = [], []
    real = TRAINER_REGISTRY[trainer]

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.w0 = [p.detach().clone() for p in self.network.parameters()]
            built.append(self)

        def train_sample(self, data, target):
            loss, pred = super().train_sample(data, target)
            calls.append((float(loss), pred.detach().flatten().clone()))
            return loss, pred

    Spy.__name__ = real.__name__
    TRAINER_REGISTRY[trainer] = Spy
    LOADER_REGISTRY["synthetic"] = _same_loader()
    try:
        out = tmp_path / f"{trainer}_{head}_{lr}"
        out.mkdir()
        log = logging.getLogger("test_net1_trainers")
        save_experiment_metrics(out, experiment._train_and_evaluate(_spec(trainer, lr, head), out, log))
    finally:
        TRAINER_REGISTRY[trainer] = real
    return load_experiment_metrics(out), built[0], calls


def _reference(net):
    """Independent forward of the frozen net: per batch, (logits at the last step, mean over steps of
    the per-step cross-entropy on the head's membrane, predictions with ties counted wrong)."""
    ref = []
    net.eval()
    with torch.no_grad():
        for x, y in _batches():
            net.reset()
            step_ce = []
            for t in range(x.size(0)):
                _, mem = net(x[t])
                step_ce.append(F.cross_entropy(mem[-1], y))
            lg = net.logits()
            tie = (lg == lg.max(1, keepdim=True).values).sum(1) > 1
            pred = lg.argmax(1).masked_fill(tie, -1)
            ref.append((float(F.cross_entropy(lg, y)), float(torch.stack(step_ce).mean()), pred))
    return ref


def test_net1_trainers_report(synthetic_dataset, tmp_path):
    """Frozen weights (lr = 0): the prediction each trainer makes during training equals the one
    evaluate() makes, so logged train accuracy equals test accuracy on identical batches; the loss
    is still last-step (BPTT, TP) or per-step (OTTT); with lr > 0 the weights move.
    Why it matters: a gap between trainers must come from the rule, not from the scoring.
    """
    seed(0)
    asked = (
        "make test-net1-trainers\npytest tests/test_report_net1_trainers.py -s\n"
        f"trainers: bptt, ottt, tp; fc_snn 20-16-{C}, integrator head (BPTT and OTTT also on the spiking head); "
        f"train batches = test batches ({N_BATCHES} x {B}), T={T}, 1 epoch, CPU"
    )
    out, checks = [], {}
    cells = [(t, "integrator") for t in TRAINERS] + [("bptt", "spiking"), ("ottt", "spiking")]
    for name, head in cells:
        m, tr, calls = _run(name, 0.0, head, tmp_path)
        em = m["epoch_metrics"][0]
        ref = _reference(tr.network)
        same_pred = all(torch.equal(c[1], r[2]) for c, r in zip(calls, ref)) and len(calls) == len(ref)
        loss_ix = 1 if name == "ottt" else 0
        loss_ok = all(abs(c[0] - r[loss_ix]) < 1e-5 for c, r in zip(calls, ref))
        out.append(
            f"{name:5s} {head:10s} train acc {em['train_accuracy']:.3f}  eval acc {em['test_accuracy']:.3f}  "
            f"batch-0 loss {calls[0][0]:.4f} (loss at {LOSS_TIMING[name]})  "
            f"batch-0 pred {calls[0][1].tolist()}"
        )
        if head == "integrator":
            checks[f"{name}: predictions during training vs evaluate() on the same batches, frozen weights -> identical"] = (
                same_pred and abs(em["train_accuracy"] - em["test_accuracy"]) < 1e-9
            )
            checks[f"{name}: loss timing ({LOSS_TIMING[name]}) -> unchanged"] = loss_ok
        else:
            checks[f"{name}: same predictions with a spiking head -> identical (read from logits())"] = (
                same_pred and abs(em["train_accuracy"] - em["test_accuracy"]) < 1e-9
            )
    for name in TRAINERS:
        _, tr, _ = _run(name, 1e-2, "integrator", tmp_path)
        moved = any(not torch.equal(a, b) for a, b in zip(tr.w0, tr.network.parameters()))
        out.append(f"{name:5s} lr=1e-2: parameters moved {moved}")
        checks[f"{name}: training moves the parameters -> yes"] = moved
    show("net1 trainers", asked, {"out": out}, checks)
