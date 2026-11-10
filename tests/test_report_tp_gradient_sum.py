"""Report for TP: under Adam, the batch update uses the gradient summed over all timesteps.
CPU only, a few seconds.

Run with ``make test-tp-gradient-sum``.

Seam: ``TPTrainer.train_sample`` in default grad mode on a tiny FC, RC and Conv, T > 1, with the
trainer's own real Adam. A spy wraps ``optimizer.step`` and records the ``.grad`` of every parameter
group (hidden, recurrent, target propagator S, output) at each step. Nothing is switched off.

The expected gradient is the sum of per-timestep contributions, taken from a separate run of the
per-step schedule: there the spy sees one step per timestep, each holding that timestep's own
contribution (in that run the spy does not call the real step, so weights stay put and the contributions are those of the batch run).
For FC and RC a hand-written derivation of Eq 11-15 (autograd on the explicit target path) checks the
hidden, recurrent and S groups independently of the trainer.
"""

import copy

import torch
import torch.nn.functional as F

from show import seed, show

T, B, C = 5, 6, 3
ALPHA, BETA, VTH, SCALE = 0.9, 0.5, 1.0, 1.0
SHAPES = {"fc": (8,), "rc": (8,), "conv": (1, 6, 6)}


class _ArcTan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= VTH).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g * SCALE / (1.0 + (torch.pi * (v - VTH)) ** 2)


def _net(kind):
    from networks import NETWORK_REGISTRY

    torch.manual_seed(0)
    if kind == "conv":
        net = NETWORK_REGISTRY["conv_snn"](
            in_shape=SHAPES[kind], num_classes=C, surrogate="atan",
            channels=[4], kernel_sizes=[3], pool_sizes=[2], paddings=[1],
        )
        with torch.no_grad():
            net.conv1.weight.mul_(3.0)
        return net
    name = {"fc": "fc_snn", "rc": "r_snn"}[kind]
    net = NETWORK_REGISTRY[name](in_shape=SHAPES[kind], num_classes=C, hidden_sizes=[10],
                                 beta=ALPHA, threshold=VTH, surrogate="atan")
    with torch.no_grad():
        first = net.synapses[0] if kind == "fc" else net.input_layers[0]
        first.weight.mul_(3.0)  # make the hidden layer fire
        if kind == "rc":
            net.recurrent_layers[0].recurrent.weight.mul_(3.0)
    return net


def _data():
    g = torch.Generator().manual_seed(3)
    data = (torch.rand(T, B, *SHAPES["fc"], generator=g) < 0.6).float()
    return data, torch.arange(B) % C


def _data_for(kind):
    if kind != "conv":
        return _data()
    g = torch.Generator().manual_seed(3)
    return (torch.rand(T, B, *SHAPES["conv"], generator=g) < 0.6).float(), torch.arange(B) % C


def _trainer(net, schedule):
    from trainers.tp_trainer import TPTrainer

    return TPTrainer(
        net, lr=1e-3, batch_size=B, beta=BETA, update_schedule=schedule,
    )


def _names(trainer):
    """Parameter groups handed to Adam, by a readable name."""
    net = trainer.network
    out = {"output W": trainer.output_layer.weight, "S": trainer.S.weight}
    out["hidden W"] = trainer.blocks[0][0].weight
    if trainer.recurrent_weights:
        out["recurrent W"] = trainer.recurrent_weights[0].weight
        out["target R0"] = trainer.target_neurons[0].recurrent.weight
    return out


def _spy(trainer, move=True):
    """Wrap the real Adam's step: record each parameter group's grad as the optimizer receives it."""
    groups = _names(trainer)
    steps = []
    real = trainer.optimizer.step

    def step(*a, **k):
        steps.append({
            n: (None if p.grad is None else p.grad.detach().clone(), p.grad is not None and p.grad.grad_fn is not None)
            for n, p in groups.items()
        })
        return real(*a, **k) if move else None  # move=False: weights stay put, to read contributions

    trainer.optimizer.step = step
    return steps


def _run(kind, schedule, move=True):
    seed(0)
    data, target = _data_for(kind)
    net = _net(kind)
    trainer = _trainer(net, schedule)
    steps = _spy(trainer, move)
    trainer.train_sample(data, target)
    return steps


def _cos(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def _compare(kind):
    """Grad handed to Adam in the batch schedule vs the sum of per-step contributions."""
    batch = _run(kind, "batch")
    per_step = _run(kind, "step", move=False)
    rows = {}
    for name in per_step[0]:
        ref = sum(s[name][0] for s in per_step)
        got = batch[-1][name][0]
        rows[name] = (_cos(got, ref), float(got.norm() / ref.norm()))
    return batch, per_step, rows


# ---------------------------------------------------------------------------
# Hand-written reference (FC and RC): Eq 11-15 on an explicit target path
# ---------------------------------------------------------------------------
def _hand_reference(kind):
    """Sum over t of d E_0^t / d (hidden W, recurrent W, S), written out without the trainer."""
    data, target = _data_for(kind)
    net = copy.deepcopy(_net(kind))
    trainer = _trainer(_net(kind), "batch")
    S = copy.deepcopy(trainer.S)
    rlif = net.recurrent_layers[0] if kind == "rc" else None
    R0 = copy.deepcopy(trainer.target_neurons[0].recurrent) if rlif else None
    w_in = (net.input_layers[0] if kind == "rc" else net.synapses[0]).weight
    params = [w_in] + ([rlif.recurrent.weight] if rlif else []) + [S.weight] + ([R0.weight] if rlif else [])
    grads = [torch.zeros_like(p) for p in params]
    HID = w_in.shape[0]

    c = F.one_hot(target, C).float()
    net.reset()
    eps_t_in = torch.zeros(B, C)
    eps_s = torch.zeros(B, HID)
    eps_t = torch.zeros(B, HID)
    v = torch.zeros(B, HID)
    s_prev = torch.zeros(B, HID)
    for t in range(T):
        for m in net.modules():  # no TBPTT: states keep their value, not their graph
            for attr in ("mem", "spk"):
                if isinstance(getattr(m, attr, None), torch.Tensor):
                    setattr(m, attr, getattr(m, attr).detach())
        spk_rec, _ = net(data[t])
        eps_t_in = BETA * eps_t_in + c
        eps_s = BETA * eps_s.detach() + spk_rec[0]
        # Target neuron = the student's: FC Leaky resets with the previous spike; RC RLeaky
        # (reset_delay=False) resets at once, on its own recurrent R~_0.
        if rlif:
            reset = (v.detach() >= VTH).float()
            v = ALPHA * v.detach() + S(c) + R0(s_prev.detach()) - reset * VTH
            s = _ArcTan.apply(v)
            v = v - (s.detach() - reset) * VTH
        else:
            v = ALPHA * v.detach() + S(c) - VTH * s_prev.detach()
            s = _ArcTan.apply(v)
        eps_t = BETA * eps_t.detach() + s
        s_prev = s
        y = F.softmax(-torch.cdist(eps_t_in, eps_t_in), dim=1).detach()
        loss = (-y * F.log_softmax(eps_s @ eps_t.t(), dim=1)).sum(1).mean()
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        grads = [a + (b if b is not None else 0.0) for a, b in zip(grads, gs)]
    names = ["hidden W"] + (["recurrent W"] if rlif else []) + ["S"] + (["target R0"] if rlif else [])
    return dict(zip(names, grads))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_gradient_at_step_is_sum_of_timestep_contributions():
    for kind in ("fc", "rc", "conv"):
        _, _, rows = _compare(kind)
        for name, (cos, ratio) in rows.items():
            assert cos > 0.999999 and abs(ratio - 1) < 1e-4, (kind, name, cos, ratio)


def test_gradient_at_step_matches_hand_derivation():
    for kind in ("fc", "rc"):
        batch = _run(kind, "batch")[-1]
        for name, ref in _hand_reference(kind).items():
            got = batch[name][0]
            assert _cos(got, ref) > 0.999999 and abs(float(got.norm() / ref.norm()) - 1) < 1e-4, (kind, name)


def test_one_optimizer_step_per_batch():
    for kind in ("fc", "rc", "conv"):
        assert len(_run(kind, "batch")) == 1


def test_output_gradient_has_no_graph():
    for kind in ("fc", "rc", "conv"):
        for s in _run(kind, "batch"):
            assert s["output W"][1] is False


def test_per_step_schedule_one_step_per_timestep_not_summed():
    for kind in ("fc", "rc", "conv"):
        steps = _run(kind, "step")
        assert len(steps) == T
        # a step sees only its own timestep: its grad differs from the running sum so far
        checked = 0
        for name in steps[0]:
            for i in range(1, T):
                earlier = sum(s[name][0] for s in steps[:i])
                if float(earlier.norm()) > 0:
                    checked += 1
                    assert not torch.allclose(steps[i][name][0], earlier + steps[i][name][0], atol=1e-8, rtol=1e-4)
        assert checked > 0


def _loss_curve(n=50):
    seed(0)
    data, target = _data()
    net = _net("fc")
    trainer = _trainer(net, "batch")
    for g in trainer.optimizer.param_groups:
        g["lr"] = 1e-2
    losses = []
    for _ in range(n):
        loss, _ = trainer.train_sample(data, target)
        losses.append(float(loss))
    return losses


def test_loss_falls_on_one_batch():
    losses = _loss_curve()
    assert losses[-1] < losses[0]


def test_report_tp_gradient_sum():
    cmp = {k: _compare(k) for k in ("fc", "rc", "conv")}
    hand = {k: _hand_reference(k) for k in ("fc", "rc")}
    batch_fc = _run("fc", "batch")[-1]
    losses = _loss_curve()

    ok_sum, details = True, []
    for kind, (_, _, rows) in cmp.items():
        for name, (cos, ratio) in rows.items():
            details.append(f"{kind.upper():4s} {name:12s} cosine {cos:.6f}, norm ratio {ratio:.6f}")
            ok_sum &= cos > 0.999999 and abs(ratio - 1) < 1e-4
    ok_hand = True
    for kind, ref in hand.items():
        batch = _run(kind, "batch")[-1]
        for name, r in ref.items():
            ok_hand &= _cos(batch[name][0], r) > 0.999999 and abs(float(batch[name][0].norm() / r.norm()) - 1) < 1e-4
    n_batch = {k: len(v[0]) for k, v in cmp.items()}
    n_step = {k: len(v[1]) for k, v in cmp.items()}
    no_graph = all(not s["output W"][1] for k in cmp for s in cmp[k][0])

    show(
        "TP gradient summed over timesteps",
        f"make test-tp-gradient-sum\ntiny FC, RC, Conv; T={T}, B={B}, classes {C}; real Adam, spy on step; CPU",
        {
            "in": [f"FC/RC input [T, B, 8], Conv input [T, B, 1, 6, 6]; update schedule batch, then step"],
            "through": ["batch: grads of all T steps summed in .grad, one Adam step after the loop",
                        "step: one Adam step per timestep, each holding that step's contribution"],
            "out": details,
            "numbers": [
                f"optimizer steps, batch schedule: {n_batch}",
                f"optimizer steps, step schedule: {n_step}",
                f"output-weight grad has grad_fn: {not no_graph}",
                f"loss, 50 steps on one batch (FC, lr 1e-2): {losses[0]:.4f} -> {losses[-1]:.4f}",
            ],
        },
        {
            "gradient at step vs independent sum of per-timestep contributions, each parameter group → cosine 1.000 and same norm, on FC, RC and Conv": ok_sum and ok_hand,
            "optimizer steps in one batch, batch schedule → 1": all(v == 1 for v in n_batch.values()),
            "output-weight gradient handed to Adam → no grad_fn": no_graph,
            "per-step schedule → one step per timestep, gradients not summed across steps": all(v == T for v in n_step.values()),
            "loss after ~50 steps on one batch → falls": losses[-1] < losses[0],
        },
    )
