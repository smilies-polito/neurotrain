"""Report for the convolutional E-prop extension (``eprop_conv``). CPU only, seconds.

Run with ``make test-eprop-conv``.

Seam: ``EpropConvTrainer.train_sample`` on tiny ``ConvSNN`` networks (max-pooled blocks) with a synthetic input.
Test 1: the deferred (backward-filtered) update equals a direct implementation of the paper's equations
(per-synapse eligibility traces, Eqs. 22-23, kappa-filtered, Eq. 28, run forward in time), on two blocks;
the ``trace: online`` variant equals its own step-by-step causal definition.
Test 2: with one conv block and symmetric feedback the update equals an autograd unroll of the same network
(triangular pseudo-derivative, reset detached, per-step CE on the running readout): E-prop is exact there.
Test 3: every weight trains, the random feedback stays fixed, and E-prop / E-prop FF still refuse a ConvSNN.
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

T, B, C, GAMMA = 12, 4, 5, 0.3
IN_SHAPE = (2, 8, 8)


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


def _net(channels, beta=0.9, theta=1.0, gain=3.0):
    from networks.conv_snn import ConvSNN

    n = len(channels)
    net = ConvSNN(in_shape=IN_SHAPE, num_classes=C, beta=beta, threshold=theta, channels=channels,
                  kernel_sizes=[3] * n, pool_sizes=[2] * n, paddings=[1] * n)
    with torch.no_grad():
        for conv in [getattr(net, f"conv{i}") for i in range(1, n + 1)]:
            conv.weight.mul_(gain)  # enough drive to fire
    return net


def _data():
    return (torch.rand(T, B, *IN_SHAPE) < 0.3).float(), torch.randint(0, C, (B,))


def _trainer_grads(net, data, target, feedback="symmetric_last", trace="exact"):
    from trainers.eprop_conv_trainer import EpropConvTrainer

    tr = EpropConvTrainer(net, lr=1e-3, batch_size=B, feedback=feedback, trace=trace, optimizer=None)
    rec = _GradRecorder(tr._weights)
    tr.optimizer = rec
    tr.train_sample(data, target)
    return [rec.acc[id(p)] for p in tr._weights], tr


def _per_synapse_reference(tr, data, target, online=False):
    """The paper's equations run forward in time with one eligibility trace per (output neuron, kernel weight).
    online: the causal variant, step by step: eps(t) = the patches of the presynaptic alpha-trace at the
    switches of step t, and no kappa-filter."""
    net = tr.network
    n = net.n_blocks
    onehot = F.one_hot(target, C).float()
    net.reset()
    eps = [None] * n
    trace = [None] * n
    grads = [torch.zeros_like(w) for w in tr._weights]
    trace_out = torch.zeros(B, net.fc.in_features)
    x_bar = [0.0] * n
    with torch.no_grad():
        per_step = []
        for t in range(T):
            spk, step = data[t], []
            for l in range(n):
                conv, k = tr.convs[l], tr.pools[l].kernel_size
                x_bar[l] = tr.alphas[l] * x_bar[l] + spk
                pre = x_bar[l] if online else spk
                patches = F.unfold(pre, conv.kernel_size, padding=conv.padding)  # [B, Cin*k*k, Hc*Wc]
                cur = conv(spk)
                pooled, idx = F.max_pool2d(cur, k, stride=k, return_indices=True)  # idx into Hc*Wc
                c_out = pooled.shape[1]
                sel = idx.flatten(2)  # [B, C, P]
                # dc_{c,p}/dW[c, :] = the input patch at the selected position
                dc = torch.stack([patches.gather(2, sel[:, c:c + 1, :].expand(-1, patches.shape[1], -1))
                                  for c in range(c_out)], dim=1)  # [B, C, Cin*k*k, P]
                spk, mem = tr.lifs[l](pooled)
                psi = tr._psi(mem, tr.thresholds[l]).flatten(2)  # [B, C, P]
                eps[l] = dc if (eps[l] is None or online) else tr.alphas[l] * eps[l] + dc
                e = psi.unsqueeze(2) * eps[l]
                trace[l] = e if (trace[l] is None or online) else tr.kappa * trace[l] + e
                step.append(trace[l].clone())
            z_last = spk.flatten(1)
            _, logits = net.lif_out(net.fc(z_last))
            err = F.softmax(logits, dim=1) - onehot
            for l in range(n):
                L = (err @ tr._feedback(l).t()).reshape(B, *tr.block_shapes[l]).flatten(2)  # [B, C, P]
                g = torch.einsum("bcp,bcip->ci", L, step[l])
                grads[l] += g.reshape(tr._weights[l].shape)
            trace_out = tr.kappa * trace_out + z_last
            grads[-1] += err.t() @ trace_out
    return grads


def _autograd_one_block(net, data, target):
    """One conv block + readout unrolled in autograd; snnTorch Leaky resets at step t+1 for a spike at t."""
    w = net.conv1.weight.detach().clone().requires_grad_()
    w_fc = net.fc.weight.detach().clone().requires_grad_()
    beta, th = float(net.lif1.beta), float(net.lif1.threshold)
    _Tri.th = th
    k = net.pool1.kernel_size
    v, vo, loss = None, torch.zeros(B, C), 0
    for t in range(T):
        cur = F.max_pool2d(F.conv2d(data[t], w, padding=net.conv1.padding), k, stride=k)
        if v is None:
            v = cur
        else:
            v = beta * v + cur - (v.detach() > th).float() * th
        z = _Tri.apply(v - th)
        vo = net.out_beta * vo + z.flatten(1) @ w_fc.t()
        loss = loss + F.cross_entropy(vo, target, reduction="sum")
    loss.backward()
    return [w.grad, w_fc.grad]


def _cos(a, b):
    a, b = a.flatten(), b.flatten()
    return float(a @ b / (a.norm() * b.norm() + 1e-30))


def _rel(a, b):
    return float((a - b).norm() / (b.norm() + 1e-30))


def test_eprop_conv_deferred_equals_per_synapse():
    """The deferred update equals the paper's per-synapse traces run forward in time, on two pooled blocks.
    Why it matters: the reordering is the whole adaptation; it must give E-prop's update exactly.
    """
    seed(0)
    asked = ("make test-eprop-conv\npytest tests/test_report_eprop_conv.py -s\n"
             f"tiny Conv {IN_SHAPE} -> 4C3-MP2 -> 6C3-MP2 -> FC {C}, T={T}, batch={B}; feedback symmetric_last and random")
    lines, rels = [], []
    for feedback, trace in (("symmetric_last", "exact"), ("random", "exact"), ("symmetric_last", "online")):
        for beta, theta in [(0.9, 1.0), (0.7, 0.5)]:
            data, target = _data()
            net = _net([4, 6], beta, theta)
            g, tr = _trainer_grads(net, data, target, feedback, trace)
            ref = _per_synapse_reference(tr, data, target, online=trace == "online")
            r = [_rel(a, b) for a, b in zip(g, ref)]
            rels += r
            lines.append(f"{feedback}/{trace} decay={beta} v_th={theta}: relative error per weight "
                         + " ".join(f"{x:.1e}" for x in r) + f"; |W1 grad|={float(ref[0].norm()):.3g}")
    checks = {"deferred vs per-synapse (exact), step-by-step (online), relative error per weight -> < 1e-5":
              all(x < 1e-5 for x in rels)}
    show("eprop-conv deferred = per-synapse", asked, {"out": lines}, checks)


def test_eprop_conv_one_block_matches_autograd():
    """With one block and symmetric feedback the update equals autograd with the reset detached.
    Why it matters: there E-prop has no approximation besides the reset; the code must reproduce it.
    """
    seed(1)
    asked = ("make test-eprop-conv\npytest tests/test_report_eprop_conv.py -s\n"
             f"tiny Conv {IN_SHAPE} -> 6C3-MP2 -> FC {C}, T={T}, batch={B}")
    lines, cosines = [], []
    for beta, theta in [(0.9, 1.0), (0.95, 0.5)]:
        data, target = _data()
        net = _net([6], beta, theta)
        g, _ = _trainer_grads(net, data, target)
        ref = _autograd_one_block(net, data, target)
        c = [_cos(a, b) for a, b in zip(g, ref)]
        cosines += c
        lines.append(f"decay={beta} v_th={theta}: cosine W_conv={c[0]:.5f} W_fc={c[1]:.5f}; "
                     f"rel. error W_conv={_rel(g[0], ref[0]):.1e}")
    checks = {"E-prop Conv vs autograd, cosine per weight -> 1.000": all(abs(c - 1) < 5e-4 for c in cosines)}
    show("eprop-conv one block", asked, {"out": lines}, checks)


def test_eprop_conv_trains_and_originals_refuse():
    """Every weight trains, the random feedback does not; E-prop and E-prop FF still refuse a ConvSNN."""
    from trainers.eprop_conv_trainer import EpropConvTrainer
    from trainers.eprop_ff_trainer import EpropFFTrainer
    from trainers.eprop_trainer import EpropTrainer

    seed(2)
    asked = ("make test-eprop-conv\npytest tests/test_report_eprop_conv.py -s\n"
             f"tiny Conv {IN_SHAPE} -> 4C3-MP2 -> 6C3-MP2 -> FC {C}, Adam, two train_sample calls")
    net = _net([4, 6])
    tr = EpropConvTrainer(net, lr=1e-2, batch_size=B)
    b_before = tr.feedback_matrices[0].detach().clone()
    w_before = [w.detach().clone() for w in tr._weights]
    losses = [float(tr.train_sample(*_data())[0]) for _ in range(2)]
    changed = [not torch.equal(a, w) for a, w in zip(w_before, tr._weights)]
    refused = []
    for cls in (EpropTrainer, EpropFFTrainer):
        try:
            cls(_net([4]), lr=1e-3, batch_size=B)
            refused.append(False)
        except TypeError:
            refused.append(True)
    lines = [f"losses {losses}", f"weights changed {changed}", f"EpropTrainer / EpropFFTrainer refuse: {refused}"]
    checks = {
        "loss -> finite": all(math.isfinite(x) for x in losses),
        "every weight -> changed": all(changed),
        "random feedback -> unchanged, not trainable": torch.equal(b_before, tr.feedback_matrices[0])
        and not tr.feedback_matrices[0].requires_grad,
        "originals on ConvSNN -> TypeError": all(refused),
    }
    show("eprop-conv trains", asked, {"out": lines}, checks)
