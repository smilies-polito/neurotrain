"""Report for E-prop without autograd. CPU only, seconds.

Run with ``make test-eprop-no-autograd``.

Seam: ``EpropTrainer.train_sample`` in default grad mode (no outer ``no_grad``, as the campaign
calls it) on a small RC with a real Adam. A spy wraps ``optimizer.step`` and records the
gradients the optimizer receives. Reference: the same batch run under an outer ``no_grad``.
Memory is read as the bytes autograd saves for backward during one training step, at T=25 and T=100.
"""

import copy
import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

B, C, N_IN, N_REC = 16, 5, 40, 30


def _net():
    from networks.r_snn import RSNN

    net = RSNN(in_shape=(N_IN,), num_classes=C, hidden_sizes=(N_REC,), beta=0.9, threshold=1.0)
    with torch.no_grad():
        net.input_layers[0].weight.mul_(3.0)  # enough drive to fire
    return net


def _trainer(net):
    from trainers.eprop_trainer import EpropTrainer

    return EpropTrainer(net, lr=1e-3, batch_size=B)  # default optimizer: Adam


def _spy(tr, seen):
    real = tr.optimizer.step

    def step(*a, **k):
        seen.append([p.grad for p in (tr._w_in, tr._w_rec, tr._w_out)])
        return real(*a, **k)

    tr.optimizer.step = step


def _batch(T):
    return (torch.rand(T, B, N_IN) < 0.3).float(), torch.randint(0, C, (B,))


def _saved_bytes(tr, data, target):
    """Bytes autograd saves for backward during one training step, in default grad mode."""
    total = [0]

    def pack(t):
        total[0] += t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        tr.train_sample(data, target)
    return total[0]


def test_eprop_no_autograd_report():
    """E-prop's update builds no autograd graph, with the same gradients, and still learns.
    Why it matters: a retained graph made memory grow with T (8 GB at T=100), so SHD would not fit.
    """
    seed(0)
    asked = (
        "make test-eprop-no-autograd\npytest tests/test_report_eprop_no_autograd.py -s\n"
        f"small RC, {N_IN}->{N_REC}->{C}, integrator head, batch={B}, default grad mode, real Adam"
    )
    net = _net()
    net_ref = copy.deepcopy(net)
    data, target = _batch(25)

    seen, seen_ref = [], []
    tr, tr_ref = _trainer(net), _trainer(net_ref)
    _spy(tr, seen)
    _spy(tr_ref, seen_ref)
    tr.train_sample(data, target)
    with torch.no_grad():
        tr_ref.train_sample(data, target)

    g, g_ref = seen[0], seen_ref[0]
    no_graph = all((not x.requires_grad) and x.grad_fn is None for x in g)
    same = all(torch.allclose(a, b, atol=1e-6, rtol=1e-5) for a, b in zip(g, g_ref))
    lines = [
        f"gradients handed to Adam: requires_grad={[x.requires_grad for x in g]} "
        f"grad_fn={[x.grad_fn for x in g]}",
        "max |grad - grad under outer no_grad| per matrix: "
        + ", ".join(f"{float((a - b).abs().max()):.2e}" for a, b in zip(g, g_ref)),
    ]

    mem = {}
    for T in (25, 100):
        d, t = _batch(T)
        mem[T] = _saved_bytes(_trainer(_net()), d, t)
    lines.append(f"bytes saved for backward in one step: T=25 {mem[25]}, T=100 {mem[100]}")

    tr = _trainer(_net())
    d, t = _batch(25)
    losses = []
    for _ in range(50):
        loss, _ = tr.train_sample(d, t)
        losses.append(float(loss))
    lines.append(f"loss on one batch: step 1 {losses[0]:.4f} -> step 50 {losses[-1]:.4f}")

    checks = {
        "gradients handed to the optimizer -> requires_grad false, no grad_fn": no_graph,
        "gradients vs the same batch under an outer no_grad -> identical": same,
        "tensors kept per training step at T=25 vs T=100 -> no growth with T": mem[100] <= mem[25],
        "loss after ~50 steps on one batch -> falls": losses[-1] < losses[0],
    }
    show("eprop no autograd", asked, {"out": lines}, checks)
