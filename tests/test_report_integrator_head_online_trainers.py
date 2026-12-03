"""Report: OSTL, OSTTP, ETLP, STSF and ES-D-RTRL train and predict on the integrator head.
CPU only, seconds.

Run with ``make test-integrator-head-online-trainers``.

Seam: ``experiment._train_and_evaluate`` (synthetic loader, 2 epochs of 3 batches, T=5, FC) for each trainer, with the network's parameters compared before and after.
Then, on frozen weights, one batch through ``trainer.train_sample`` (the training-time prediction)
and through the network + ``logits()`` (what ``evaluate()`` reads), sample by sample.
"""

import copy
import logging
import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

TRAINERS = ("ostl", "osttp", "etlp", "stsf", "esd_rtrl")
T, B, C, EPOCHS = 5, 4, 4, 2
MODEL = {"name": "fc_snn", "in_shape": [20], "num_classes": C, "hidden_sizes": [8]}


def _spec(trainer: str):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name=f"integrator_head_{trainer}",
        opt=False,
        trainer={"name": trainer, "lr": 1e-2},
        model=dict(MODEL),
        dataset={"name": "synthetic", "T": T},
        runtime={"epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": B, "metrics": False},
    )


def _train(trainer: str, tmp_path):
    """Run the cell; returns (metrics, did the parameters move)."""
    import experiment
    from trainers import TRAINER_REGISTRY

    built = []
    real = TRAINER_REGISTRY[trainer]

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self._w0 = [p.detach().clone() for p in self.network.parameters()]
            built.append(self)

    Spy.__name__ = real.__name__
    TRAINER_REGISTRY[trainer] = Spy
    try:
        out = tmp_path / trainer
        out.mkdir()
        metrics = experiment._train_and_evaluate(_spec(trainer), out, logging.getLogger("integrator_head_online_trainers"))
    finally:
        TRAINER_REGISTRY[trainer] = real
    tr = built[0]
    moved = any(not torch.equal(a, b) for a, b in zip(tr._w0, tr.network.parameters()))
    finite = all(bool(torch.isfinite(p).all()) for p in tr.network.parameters())
    return metrics, moved and finite


def _frozen_agreement(trainer: str):
    """Training-time prediction vs the network's logits() on the same batch, weights restored."""
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    torch.manual_seed(3)
    m = dict(MODEL)
    net = NETWORK_REGISTRY[m.pop("name")](**{**m, "in_shape": tuple(m["in_shape"])})
    tr = TRAINER_REGISTRY[trainer](network=net, lr=1e-2, batch_size=B, seed=7)
    data = (torch.rand(T, B, 20) < 0.5).float()
    target = torch.randint(0, C, (B,))
    state = copy.deepcopy(net.state_dict())
    _, pred = tr.train_sample(data, target)
    net.load_state_dict(state)
    net.reset()
    for t in range(T):
        net(data[t])
    return pred.view(-1), net.logits().argmax(1)


def test_integrator_head_online_trainers_report(synthetic_dataset, tmp_path):
    """Each of the five trains on the integrator head and predicts from it.
    Why it matters: the heatmap compares gradient quality, so the five must be scored on the same readout.
    """
    seed(0)
    asked = (
        "make test-integrator-head-online-trainers\npytest tests/test_report_integrator_head_online_trainers.py -s\n"
        f"fc_snn 20-8-{C}, integrator head; synthetic loader, {EPOCHS} epochs; T={T}, batch={B}"
    )
    lines, checks = [], {}
    for name in TRAINERS:
        try:
            metrics, moved = _train(name, tmp_path)
            ran = True
        except Exception as e:  # noqa: BLE001 - shown in the report
            lines.append(f"{name:9s} failed: {type(e).__name__}: {e}")
            ran = moved = False
            metrics = None
        checks[f"{name}: trains on the integrator head -> runs, parameters move"] = ran and moved
        try:
            pred, ref = _frozen_agreement(name)
            same = bool(torch.equal(pred, ref))
            lines.append(f"{name:9s} train-time pred {pred.tolist()}  logits().argmax {ref.tolist()}")
        except Exception as e:  # noqa: BLE001
            same = False
            lines.append(f"{name:9s} frozen comparison failed: {type(e).__name__}: {e}")
        checks[f"{name}: train-time prediction vs evaluate(), frozen weights -> identical"] = same
        if metrics:
            lines.append(f"{name:9s} train_loss {metrics['train_loss']:.4f}  updates {metrics['update_count']}")
    show("integrator head: online trainers", asked, {"out": lines}, checks)
