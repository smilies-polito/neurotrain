"""Report for the feed-forward E-prop extension (``eprop_ff``). CPU only, seconds.

Run with ``make test-eprop-ff``.

Seam: ``EpropFFTrainer.train_sample`` on tiny ``FCSNN`` networks with a synthetic spike input.
Test 1: with one hidden layer the gradient handed to the optimizer equals, per weight matrix, an
autograd unroll of the same network (triangular pseudo-derivative, reset detached, snnTorch
Leaky's delayed reset, summed per-step CE on the running readout): E-prop on one feed-forward
layer is exact, there is no spike-to-membrane path to cut. Two networks with a decay and
threshold far from the paper's (0.9 / 1.0 and 0.95 / 0.5).
Test 2: with two hidden layers every weight trains, the random feedback matrix stays fixed, and
the original ``EpropTrainer`` still refuses an FC network.
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, C, N_IN, N_HID, GAMMA = 20, 16, 5, 40, 30, 0.3
NETS = [(0.9, 1.0), (0.95, 0.5)]


class _Tri(torch.autograd.Function):
    """Triangular pseudo-derivative gamma/th * max(0, 1 - |x|/th), x = v - th."""

    th = 1.0

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).float()

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * GAMMA / _Tri.th * torch.clamp(1 - x.abs() / _Tri.th, min=0)


class _GradRecorder:
    """Fake optimizer: sums the gradients it is given, never steps (weights stay frozen)."""

    def __init__(self, params):
        self.params = list(params)
        self.acc = {id(p): torch.zeros_like(p) for p in self.params}

    def step(self):
        for p in self.params:
            if p.grad is not None:
                self.acc[id(p)] += p.grad

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None


def _net(hidden, beta=0.9, theta=1.0):
    from networks.fc_snn import FCSNN

    net = FCSNN(in_shape=(N_IN,), num_classes=C, hidden_sizes=hidden, beta=beta, threshold=theta)
    with torch.no_grad():
        for syn in net.synapses[:-1]:
            syn.weight.mul_(3.0)  # enough drive to fire
    return net


def _eprop_ff_grads(net, data, target):
    from trainers.eprop_ff_trainer import EpropFFTrainer

    w = [s.weight for s in net.synapses]
    rec = _GradRecorder(w)
    tr = EpropFFTrainer(net, lr=1e-3, batch_size=B, optimizer=rec)
    tr.train_sample(data, target)
    return [rec.acc[id(p)] for p in w], tr


def _autograd_reference(net, data, target, kappa):
    """One hidden layer unrolled in autograd. snnTorch Leaky resets at step t+1 for a spike at t."""
    w_in = net.synapses[0].weight.detach().clone().requires_grad_()
    w_out = net.synapses[1].weight.detach().clone().requires_grad_()
    beta = float(net.neurons[0].beta)
    th = float(net.neurons[0].threshold)
    _Tri.th = th
    v = torch.zeros(B, N_HID)
    vo = torch.zeros(B, C)
    loss = 0
    for t in range(T):
        reset_prev = (v.detach() > th).float()
        v = beta * v + data[t] @ w_in.t() - reset_prev * th
        z = _Tri.apply(v - th)
        vo = kappa * vo + z @ w_out.t()
        loss = loss + F.cross_entropy(vo, target, reduction="sum")
    loss.backward()
    return [w_in.grad, w_out.grad]


def _cos(a, b):
    a, b = a.flatten(), b.flatten()
    return float(a @ b / (a.norm() * b.norm() + 1e-30))


def test_eprop_ff_one_layer_matches_reference():
    """With one hidden layer, E-prop FF's gradient equals the autograd reference, whatever decay and threshold.
    Why it matters: one layer is the original E-prop with no recurrent weights; the extension must not change it.
    """
    seed(0)
    asked = (
        "make test-eprop-ff\npytest tests/test_report_eprop_ff.py -s\n"
        f"tiny FC, {N_IN}->{N_HID}->{C}, integrator head, T={T}, batch={B}; (decay, threshold) in {NETS}"
    )
    lines, cosines, alpha_ok, vth_ok = [], [], True, True
    for beta, theta in NETS:
        data = (torch.rand(T, B, N_IN) < 0.3).float()
        target = torch.randint(0, C, (B,))
        net = _net((N_HID,), beta, theta)
        g, tr = _eprop_ff_grads(net, data, target)
        ref = _autograd_reference(net, data, target, net.out_beta)
        c = [_cos(a, b) for a, b in zip(g, ref)]
        cosines += c
        alpha_ok &= math.isclose(tr.alphas[0], beta, rel_tol=1e-6)
        vth_ok &= math.isclose(tr.thresholds[0], theta, rel_tol=1e-6)
        lines.append(
            f"network decay={beta} v_th={theta}: trainer alpha={tr.alphas[0]:.4f} v_th={tr.thresholds[0]:.4f}; "
            f"cosine W_in={c[0]:.4f} W_out={c[1]:.4f}"
        )

    checks = {
        "E-prop FF gradient vs autograd, cosine per weight matrix -> 1.000": all(abs(c - 1.0) < 5e-4 for c in cosines),
        "α and v_th used by the trainer -> the network's": alpha_ok and vth_ok,
    }
    show("eprop-ff one layer", asked, {"out": lines}, checks)


def test_eprop_ff_trains_and_original_refuses():
    """On two hidden layers every weight trains and the fixed feedback does not; the original E-prop still refuses FC.
    Why it matters: the extension must train a deep network without touching the original trainer's restriction.
    """
    from trainers.eprop_ff_trainer import EpropFFTrainer
    from trainers.eprop_trainer import EpropTrainer

    seed(1)
    asked = (
        "make test-eprop-ff\npytest tests/test_report_eprop_ff.py -s\n"
        f"tiny FC, {N_IN}->16->16->{C}, default Adam, T={T}, batch={B}, two train_sample calls"
    )
    net = _net((16, 16))
    tr = EpropFFTrainer(net, lr=1e-2, batch_size=B)
    b_before = tr.feedback_matrices[0].detach().clone()
    w_before = [s.weight.detach().clone() for s in net.synapses]
    losses = []
    for _ in range(2):
        data = (torch.rand(T, B, N_IN) < 0.3).float()
        target = torch.randint(0, C, (B,))
        loss, pred = tr.train_sample(data, target)
        losses.append(float(loss))
    changed = [not torch.equal(w, s.weight) for w, s in zip(w_before, net.synapses)]

    try:
        EpropTrainer(_net((16,)), lr=1e-3, batch_size=B)
        refused = False
    except TypeError:
        refused = True

    lines = [f"losses {losses}", f"weights changed per layer {changed}", f"original E-prop on FC raises TypeError: {refused}"]
    checks = {
        "loss -> finite": all(math.isfinite(x) for x in losses),
        "every weight matrix -> changed": all(changed),
        "random feedback matrix -> unchanged, not trainable": torch.equal(b_before, tr.feedback_matrices[0])
        and not tr.feedback_matrices[0].requires_grad,
        "original EpropTrainer on FCSNN -> TypeError": refused,
    }
    show("eprop-ff two layers", asked, {"out": lines}, checks)
