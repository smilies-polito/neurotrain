"""Report for TR2: E-prop computes exact (symmetric) e-prop. CPU only, seconds.

Run with ``make test-tr2-eprop``.

Seam: ``EpropTrainer.train_sample`` on a tiny RC (RSNN, integrator head) with a synthetic spike
input; the gradient it hands to the optimizer (one step per batch) is recorded and compared, per
weight matrix, with an independent reference. The reference is the code-review-v2 script
(``code-review-v2-scripts/trainers_b/eprop_vs_bptt.py``, ``manual_ref``): the same network
unrolled by hand in autograd, reset detached, triangular pseudo-derivative at the pre-reset
membrane, and the recurrent spike path cut in time (what e-prop computes exactly for one layer).
Two networks with a decay and threshold far from the paper's (0.9 / 1.0 and 0.95 / 0.5).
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

T, B, C, N_IN, N_REC, GAMMA = 20, 16, 5, 40, 30, 0.3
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


def _net(beta, theta):
    from networks.r_snn import RSNN

    net = RSNN(in_shape=(N_IN,), num_classes=C, hidden_sizes=(N_REC,), beta=beta,
               threshold=theta, out_integrator=True)
    with torch.no_grad():
        net.input_layers[0].weight.mul_(3.0)  # enough drive to fire
    return net


def _eprop_grads(net, data, target):
    from trainers.eprop_trainer import EpropTrainer

    w = [net.input_layers[0].weight, net.recurrent_layers[0].recurrent.weight, net.fc_out.weight]
    rec = _GradRecorder(w)
    tr = EpropTrainer(net, lr=1e-3, batch_size=B, optimizer=rec)
    with torch.no_grad():
        tr.train_sample(data, target)
    return [rec.acc[id(p)] for p in w], tr


def _exact_eprop(net, data, target, kappa):
    """Autograd reference: reset detached, recurrent spike path cut in time, summed per-step CE."""
    w_in = net.input_layers[0].weight.detach().clone().requires_grad_()
    w_rec = net.recurrent_layers[0].recurrent.weight.detach().clone().requires_grad_()
    w_out = net.fc_out.weight.detach().clone().requires_grad_()
    beta = float(net.recurrent_layers[0].beta)
    th = float(net.recurrent_layers[0].threshold)
    _Tri.th = th
    v = torch.zeros(B, N_REC)
    z = torch.zeros_like(v)
    vo = torch.zeros(B, C)
    loss = 0
    for t in range(T):
        reset_prev = (v > th).float()
        vpre = beta * v + data[t] @ w_in.t() + z.detach() @ w_rec.t() - reset_prev * th
        z = _Tri.apply(vpre - th)
        v = vpre - (z.detach() - reset_prev) * th
        vo = kappa * vo + z @ w_out.t()
        loss = loss + F.cross_entropy(vo, target, reduction="sum")
    loss.backward()
    return [w_in.grad, w_rec.grad, w_out.grad]


def _cos(a, b):
    a, b = a.flatten(), b.flatten()
    return float(a @ b / (a.norm() * b.norm() + 1e-30))


def test_tr2_eprop_report():
    """E-prop's gradient equals exact e-prop on networks whose decay and threshold differ from the paper's.
    Why it matters: the table compares rules; E-prop must run the rule, not an approximation of it.
    """
    seed(0)
    asked = (
        "make test-tr2-eprop\npytest tests/test_report_tr2_eprop.py -s\n"
        f"tiny RC, {N_IN}->{N_REC}->{C}, integrator head, T={T}, batch={B}; "
        f"(decay, threshold) in {NETS}"
    )
    lines, cosines, alpha_ok, vth_ok, pre_ok = [], [], True, True, True
    for beta, theta in NETS:
        data = (torch.rand(T, B, N_IN) < 0.3).float()
        target = torch.randint(0, C, (B,))
        net = _net(beta, theta)
        g, tr = _eprop_grads(net, data, target)
        ref = _exact_eprop(net, data, target, tr.kappa)
        c = [_cos(a, b) for a, b in zip(g, ref)]
        cosines += c
        alpha_ok &= math.isclose(tr.alpha, beta, rel_tol=1e-6)
        vth_ok &= math.isclose(tr.threshold, theta, rel_tol=1e-6)
        lines.append(
            f"network decay={beta} v_th={theta}: trainer alpha={tr.alpha:.4f} v_th={tr.threshold:.4f}; "
            f"cosine W_in={c[0]:.4f} W_rec={c[1]:.4f} W_out={c[2]:.4f}"
        )

        # RC membrane exposed: the pre-reset membrane is the paper's v^t (Eq. 6), recomputed here
        # from the weights and the previous stored state, not from the layer's own code
        net.reset()
        rl = net.recurrent_layers[0]
        m_prev = torch.zeros(B, N_REC)
        z_prev = torch.zeros(B, N_REC)
        with torch.no_grad():
            for t in range(T):
                spk, mem = net(data[t])
                r = (m_prev > theta).float()
                want = (beta * m_prev + data[t] @ net.input_layers[0].weight.t()
                        + z_prev @ rl.recurrent.weight.t() - r * theta)
                pre_ok &= torch.allclose(net.pre_reset_mem[0], want, atol=1e-5)
                pre_ok &= torch.equal(spk[0], (want > theta).float())
                m_prev, z_prev = mem[0].clone(), spk[0].clone()
    lines.append(f"pre_reset_mem equals beta*m + W_in x + W_rec z - reset*v_th and spikes where it crosses v_th, all steps  {pre_ok}")

    checks = {
        "E-prop gradient vs exact e-prop, cosine per weight matrix -> 1.000": all(
            abs(c - 1.0) < 5e-4 for c in cosines
        ),
        "α and v_th used by the trainer -> the network's": alpha_ok and vth_ok,
        "RC membrane exposed -> pre-reset": pre_ok,
    }
    show("tr2 e-prop", asked, {"out": lines}, checks)
