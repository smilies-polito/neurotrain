"""Report for the DECOLLE pooling switches (spec 8_launch-fixes, D6): on a pooled Conv block the position
a max-pool window selects comes from the current of that timestep (the one that went through the pool),
and the modulation is sent back to that position and applied to the filtered trace. CPU only, synthetic
input, a few seconds.

Run with ``make test-decolle-pool-switches``.

Seam: ``TRAINER_REGISTRY["decolle"]`` on ``NETWORK_REGISTRY["conv_snn"]``, ``train_sample`` with the
trainer's own Adam. Spies: the modulation map the trainer hands to its Conv update (one call per
timestep) and the ``.grad`` that reaches ``optimizer.step``. Expected positions are worked by hand.
"""

import sys
from pathlib import Path

import torch

from show import seed, show
from test_report_tr7_decolle import (
    B as TR7_B,
    TINY,
    TINY_SHAPE,
    _autograd_grads,
    _local_grads,
    _net,
    _trainer,
)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BETA = 0.9


def _one_window_net():
    """1x1 conv (weight 1), one 2x2 max-pool window over a 1x2x2 input: four positions, one pooled cell."""
    from networks import NETWORK_REGISTRY

    net = NETWORK_REGISTRY["conv_snn"](
        in_shape=(1, 2, 2), num_classes=2, beta=BETA, threshold=0.1,
        channels=[1], kernel_sizes=[1], pool_sizes=[2], paddings=[0],
    )
    with torch.no_grad():
        net.conv1.weight.fill_(1.0)
    return net


def _two_step_run():
    """Inputs [2,0] then [0,1] on the top row of the window; returns per-timestep mod maps and grads."""
    from trainers import TRAINER_REGISTRY

    net = _one_window_net()
    tr = TRAINER_REGISTRY["decolle"](
        network=net, lr=0.0, batch_size=1, seed=0, surrogate="sigmoid", surrogate_scale=5.0,
        update_schedule="step",
    )
    mods, grads = [], []
    real_update, real_step = tr._update_conv, tr._optimizer_step

    def spy_update(weight, mod_map, p_map, *a, **kw):
        mods.append(mod_map.detach().clone().flatten())
        return real_update(weight, mod_map, p_map, *a, **kw)

    def spy_step():
        grads.append(net.conv1.weight.grad.detach().clone().flatten())
        real_step()

    tr._update_conv, tr._optimizer_step = spy_update, spy_step
    x = torch.zeros(2, 1, 1, 2, 2)
    x[0, 0, 0, 0, 0] = 2.0
    x[1, 0, 0, 0, 1] = 1.0
    tr.reset()
    tr.train_sample(x, torch.tensor([1]))
    return mods, grads


def _train_medium_step():
    g = torch.Generator().manual_seed(0)
    tr = _trainer(_net((3, 32, 32), preset="medium"))
    x = (torch.rand(6, 2, 3, 32, 32, generator=g) < 0.3).float()
    y = torch.tensor([0, 2])
    seen = []
    real = tr._optimizer_step

    def spy():
        seen.extend(p.grad.clone() for grp in tr.optimizer.param_groups for p in grp["params"] if p.grad is not None)
        real()

    tr._optimizer_step = spy
    tr.reset()
    tr.train_sample(x, y)
    return seen


def _loss_curve(steps=50):
    from trainers import TRAINER_REGISTRY

    g = torch.Generator().manual_seed(0)
    tr = TRAINER_REGISTRY["decolle"](
        network=_net(TINY_SHAPE, **TINY), lr=1e-2, batch_size=TR7_B, seed=0,
        surrogate="sigmoid", surrogate_scale=5.0,
    )
    x = (torch.rand(6, TR7_B, *TINY_SHAPE, generator=g) < 0.5).float()
    y = torch.tensor([0, 1, 2, 1])
    losses = []
    for _ in range(steps):
        tr.reset()
        loss, _ = tr.train_sample(x, y)
        losses.append(float(loss))
    return losses


def test_decolle_pool_switches_report():
    """Why it matters: with switches taken from the trace, credit returns to a position that the forward
    pool did not select, so the update does not follow the unit that drove the output."""
    seed(0)
    mods, grads = _two_step_run()
    m2 = mods[1]
    pos = [i for i, v in enumerate(m2.tolist()) if v != 0.0]
    only1 = pos == [1]
    # By hand: trace after step 2 = 0.9*[2,0] + [0,1] = [1.8, 1]; the current at step 2 is [0,1]
    # (weight 1), so the forward pool selects position 1. The weight gradient is mod(1) * trace(1).
    trace1 = 1.0
    grad_ok = bool(len(grads) == 2 and torch.allclose(grads[1], m2[1:2] * trace1, rtol=1e-5, atol=1e-8))

    tr = _trainer(_net(TINY_SHAPE, **TINY))
    g = torch.Generator().manual_seed(0)
    x1 = (torch.rand(1, TR7_B, *TINY_SHAPE, generator=g) < 0.5).float()
    y1 = torch.tensor([0, 1, 2, 1])
    got = _local_grads(tr, x1, y1)
    ref = _autograd_grads(tr.network, tr, x1, y1)
    t1_ok = all(torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(got, ref))

    medium = _train_medium_step()
    finite = len(medium) > 0 and all(bool(torch.isfinite(t).all()) for t in medium)

    losses = _loss_curve(50)
    falls = losses[-1] < losses[0]

    show(
        "DECOLLE pool switches",
        "make test-decolle-pool-switches\n1x1 conv (weight 1), one 2x2 pool window, inputs [2,0] then [0,1], "
        f"beta {BETA}, CPU; then T=1 tiny Conv, medium Conv T=6 B=2, tiny Conv 50 steps",
        {
            "in": ["t1 input (top row) [2, 0]; t2 input (top row) [0, 1]; trace after t2 by hand [1.8, 1]"],
            "through": [
                "forward pool selects, at t2, the position of the largest current: current [0, 1] -> position 1",
                f"modulation map sent to the Conv update at t1  {mods[0].tolist()}",
                f"modulation map sent to the Conv update at t2  {m2.tolist()}",
            ],
            "out": [
                f"positions with non-zero modulation at t2  {pos}",
                f"weight grad at t2 {float(grads[1]):.6f} vs modulation[1] x trace[1] {float(m2[1] * trace1):.6f}",
            ],
            "numbers": [
                f"medium Conv T=6: {len(medium)} gradient tensors, all finite: {finite}",
                f"loss step 1 {losses[0]:.4f} -> step 50 {losses[-1]:.4f}",
            ],
        },
        {
            "position chosen at timestep 2 → position 1, the one the forward pool selected": only1,
            "modulation sent back at timestep 2 → reaches position 1 only": only1 and grad_ok,
            "T=1 → same update as the existing autograd comparison": t1_ok,
            "medium Conv at T=6, one training step → runs, gradients finite": finite,
            "loss after ~50 steps on one batch → falls": falls,
        },
    )
    assert only1 and grad_ok and t1_ok and finite and falls
