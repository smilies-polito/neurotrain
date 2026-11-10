"""Report for TR4: TP's target path carries the recurrent term on RC (block 0 through the target
propagator's own R~_0, as the reference's target_propagator.rc), runs the network's own neuron
dynamics, and the output-layer update uses the undecayed trace of the last hidden layer (the exact
CE gradient for an integrator head).
CPU only, a few seconds.

Run with ``make test-tr4-tp``.

Seam: ``TPTrainer.train_sample`` on a tiny RC and a tiny FC, synthetic input, ``use_optimizer=False``
so the accumulated ``.grad`` of each weight is readable after the call. The expected gradients come
from an independent re-derivation in this file (explicit Eq 1, 2, 11-15 with autograd for the RC;
the closed-form delta rule for the FC output), not from the trainer.
"""

import copy

import torch
import torch.nn.functional as F

from show import seed, show

T, B = 4, 6
IN, HID, C = 8, 10, 3
ALPHA, BETA, VTH, SCALE = 0.9, 0.5, 1.0, 1.0


class _ArcTan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v >= VTH).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g * SCALE / (1.0 + (torch.pi * (v - VTH)) ** 2)


def _data_and_target():
    g = torch.Generator().manual_seed(3)
    data = (torch.rand(T, B, IN, generator=g) < 0.6).float()
    target = torch.arange(B) % C
    return data, target


def _rc_net():
    from networks import NETWORK_REGISTRY

    torch.manual_seed(0)
    net = NETWORK_REGISTRY["r_snn"](
        in_shape=(IN,), num_classes=C, hidden_sizes=[HID], beta=ALPHA, threshold=VTH, surrogate="atan"
    )
    with torch.no_grad():
        net.input_layers[0].weight.mul_(3.0)  # make the hidden layer fire
        net.recurrent_layers[0].recurrent.weight.mul_(3.0)
    return net


def _fc_net():
    from networks import NETWORK_REGISTRY

    torch.manual_seed(0)
    net = NETWORK_REGISTRY["fc_snn"](
        in_shape=(IN,), num_classes=C, hidden_sizes=[HID], beta=ALPHA, threshold=VTH, surrogate="atan"
    )
    with torch.no_grad():
        net.synapses[0].weight.mul_(3.0)
    return net


def _trainer(net):
    from trainers.tp_trainer import TPTrainer

    return TPTrainer(
        net, lr=1e-3, batch_size=B, beta=BETA, use_optimizer=False,
    )


# ---------------------------------------------------------------------------
# RC: independent re-derivation of the hidden-layer gradients
# ---------------------------------------------------------------------------
def _reference_rc_grads(net, S, R0, data, target, recurrent_term: bool):
    """Gradients of sum_t E_0^t (Eq 13) wrt input, recurrent, S and R~_0 weights, written out by hand.

    Target neuron = the student's RLeaky (subtract reset, reset_delay=False): reset = H(v - vth) of
    the post-reset membrane, v' = alpha v + S c* + R~_0 s~(t-1) - reset vth, s~ = H(v' - vth),
    then v = v' - (s~ - reset) vth."""
    net = copy.deepcopy(net)
    S = copy.deepcopy(S)
    R0 = copy.deepcopy(R0)
    rlif = net.recurrent_layers[0]
    w_rec = rlif.recurrent.weight
    w_in = net.input_layers[0].weight
    params = [w_in, w_rec, S.weight, R0.weight]
    grads = [torch.zeros_like(p) for p in params]

    c = F.one_hot(target, C).float()
    net.reset()
    eps_t_in = torch.zeros(B, C)
    eps_s = torch.zeros(B, HID)
    eps_t = torch.zeros(B, HID)
    v = torch.zeros(B, HID)
    s_prev = torch.zeros(B, HID)
    for t in range(T):
        rlif.mem = rlif.mem.detach()
        rlif.spk = rlif.spk.detach()
        net.lif_out.mem = net.lif_out.mem.detach()
        spk_rec, _ = net(data[t])

        eps_t_in = BETA * eps_t_in + c
        eps_s = BETA * eps_s.detach() + spk_rec[0]

        rec = R0(s_prev.detach()) if recurrent_term else 0.0
        reset = (v.detach() >= VTH).float()
        v = ALPHA * v.detach() + S(c) + rec - reset * VTH
        s = _ArcTan.apply(v)
        v = v - (s.detach() - reset) * VTH
        eps_t = BETA * eps_t.detach() + s
        s_prev = s

        y = F.softmax(-torch.cdist(eps_t_in, eps_t_in), dim=1).detach()
        loss = (-y * F.log_softmax(eps_s @ eps_t.t(), dim=1)).sum(1).mean()
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        grads = [a + (b if b is not None else 0.0) for a, b in zip(grads, gs)]
    return grads


def _rc_run():
    seed(0)
    data, target = _data_and_target()
    net = _rc_net()
    trainer = _trainer(net)
    R0 = trainer.target_neurons[0].recurrent
    ref_with = _reference_rc_grads(net, trainer.S, R0, data, target, True)
    ref_without = _reference_rc_grads(net, trainer.S, R0, data, target, False)
    trainer.train_sample(data, target)
    got = [
        net.input_layers[0].weight.grad.detach(),
        net.recurrent_layers[0].recurrent.weight.grad.detach(),
        trainer.S.weight.grad.detach(),
        R0.weight.grad.detach(),
    ]
    return got, ref_with, ref_without


def test_rc_update_matches_formula_with_recurrent_term():
    got, ref_with, ref_without = _rc_run()
    for g, r in zip(got, ref_with):
        assert torch.allclose(g, r, atol=1e-6, rtol=1e-4)
    # the recurrent term must matter, otherwise the check proves nothing
    assert not torch.allclose(got[2], ref_without[2], atol=1e-6, rtol=1e-4)


# ---------------------------------------------------------------------------
# FC: output update trace
# ---------------------------------------------------------------------------
def _reference_output_grad(net, data, target, decayed: bool):
    net = copy.deepcopy(net)
    net.reset()
    c = F.one_hot(target, C).float()
    w_out = net.synapses[-1].weight
    mem = torch.zeros(B, C)
    trace = torch.zeros(B, HID)
    grad = torch.zeros_like(w_out)
    with torch.no_grad():
        for t in range(T):
            spk_rec, _ = net(data[t])
            h = spk_rec[0]
            trace = (BETA * trace + h) if decayed else (trace + h)
            mem = mem + h @ w_out.t()  # out_beta = 1: running sum
            grad += (F.softmax(mem, dim=1) - c).t() @ trace / B
    return grad


def _fc_run():
    seed(0)
    data, target = _data_and_target()
    net = _fc_net()
    trainer = _trainer(net)
    ref_paper = _reference_output_grad(net, data, target, decayed=False)
    ref_decayed = _reference_output_grad(net, data, target, decayed=True)
    trainer.train_sample(data, target)
    return net.synapses[-1].weight.grad.detach(), ref_paper, ref_decayed


def test_output_update_uses_undecayed_trace():
    got, ref_paper, ref_decayed = _fc_run()
    assert torch.allclose(got, ref_paper, atol=1e-6, rtol=1e-4)
    assert not torch.allclose(ref_paper, ref_decayed, atol=1e-6, rtol=1e-4)


def test_tp_rejects_decaying_output_head():
    import pytest

    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    net = NETWORK_REGISTRY["fc_snn"](in_shape=(IN,), num_classes=C, hidden_sizes=[HID], out_beta=0.9)
    with pytest.raises(ValueError, match="out_beta"):
        TRAINER_REGISTRY["tp"](network=net, lr=1e-3, batch_size=B)


def _maxdiff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def test_report_tr4_tp():
    got, ref_with, ref_without = _rc_run()
    got_o, ref_paper, ref_decayed = _fc_run()
    names = ["input W", "recurrent W", "S", "target R0"]

    show(
        "TP, recurrent term and output trace",
        f"make test-tr4-tp\ntiny RC r_snn {IN}-{HID}-{C} and tiny FC {IN}-{HID}-{C}, binary input "
        f"[T={T}, B={B}, {IN}], network beta={ALPHA} threshold={VTH} ArcTan surrogate, trace beta={BETA}, CPU",
        {
            "in": [f"input [T, B, features] = [{T}, {B}, {IN}]", f"classes {C}, update schedule batch"],
            "through": [
                "RC: target = the student's RLeaky on S c* + R~_0 s~(t-1) (own R~_0, not the student's W_rec)",
                "FC: output update (softmax(mem_out) - c*) x trace, summed over t",
            ],
            "out": [
                *[f"RC {n} grad max |trainer - formula| = {d:.2e}" for n, d in zip(names, [float((g - r).abs().max()) for g, r in zip(got, ref_with)])],
                f"FC output grad max |trainer - paper trace| = {float((got_o - ref_paper).abs().max()):.2e}",
            ],
            "numbers": [
                f"RC S grad, formula without the recurrent term: max diff {float((got[2] - ref_without[2]).abs().max()):.2e}",
                f"FC output grad, decayed trace (beta={BETA}): max diff {float((got_o - ref_decayed).abs().max()):.2e}",
            ],
        },
        {
            "RC update vs TP's formula with the recurrent term → match": all(
                torch.allclose(g, r, atol=1e-6, rtol=1e-4) for g, r in zip(got, ref_with)
            )
            and not torch.allclose(got[2], ref_without[2], atol=1e-6, rtol=1e-4),
            "output update trace → the paper's (not decayed)": torch.allclose(
                got_o, ref_paper, atol=1e-6, rtol=1e-4
            )
            and not torch.allclose(ref_paper, ref_decayed, atol=1e-6, rtol=1e-4),
        },
    )
