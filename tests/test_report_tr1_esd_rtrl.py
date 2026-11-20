"""Report for TR1: ES-D-RTRL updates every layer, the output layer exactly, and uses the reset the neuron really has.
CPU only, seconds.

Run with ``make test-tr1-esd-rtrl``.

Seam: ``ESDRTRLTrainer.train_sample`` on a tiny ``fc_snn`` (one hidden layer) and a tiny ``r_snn``, ``use_optimizer=False`` so the
weight gradients stay in ``.grad``. References written in the test: (1) the output weight gradient by autograd of
sum_t L_t . mem_out_t with L_t = dCE_t/dmem_out detached and mem_out the integrator (decay out_beta) of the hidden spikes, which a
copy of the net records on the same input; (2) the hidden gradient by BPTT on a copy of the net (cosine reported, must be > 0);
(3) ``_hidden_jacobian_diag`` against the reset mechanism of the neuron.
"""

import copy

import torch
import torch.nn.functional as F

from show import seed, show

T, B, C, N_IN, N_HID = 8, 4, 3, 6, 10


def _cosine(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def _build(kind):
    from networks import NETWORK_REGISTRY

    seed(0)
    net = NETWORK_REGISTRY[kind](in_shape=(N_IN,), num_classes=C, hidden_sizes=[N_HID], reset_mechanism="subtract")
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "recurrent" not in name:
                p.abs_().mul_(1.5)  # strong drive: some hidden neurons spike
    return net


def _hidden_spikes_and_bptt(net, x, y):
    """On a copy: the hidden spikes per step, and the BPTT gradient of sum_t CE(mem_out_t) for every weight."""
    twin = copy.deepcopy(net)
    twin.reset()
    spikes, loss = [], 0.0
    for t in range(T):
        spk_rec, mem_rec = twin(x[t])
        spikes.append(spk_rec[-2].detach())
        loss = loss + F.cross_entropy(mem_rec[-1], y)
    grads = torch.autograd.grad(loss, [p for p in twin.parameters()])
    return spikes, dict(zip([n for n, _ in twin.named_parameters()], grads))


def _output_reference(w_out, beta_out, spikes, mem_out_history, y):
    eps = torch.zeros(B, N_HID)
    grad = torch.zeros_like(w_out)
    for t in range(T):
        eps = beta_out * eps + spikes[t]
        signal = (F.softmax(mem_out_history[t], dim=1) - F.one_hot(y, C).float()) / B
        grad += signal.t() @ eps
    return grad


def _train(kind):
    net = _build(kind)
    from trainers import TRAINER_REGISTRY

    x = torch.rand(T, B, N_IN) + 0.5
    y = torch.randint(0, C, (B,))
    spikes, bptt = _hidden_spikes_and_bptt(net, x, y)
    twin = copy.deepcopy(net)
    twin.reset()
    mem_out = [twin(x[t])[1][-1].detach() for t in range(T)]
    trainer = TRAINER_REGISTRY["esd_rtrl"](network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False)
    net(torch.rand(B + 3, N_IN))  # an earlier forward pass with another batch size (evaluation, the last short batch)
    trainer.train_sample(x, y)
    return net, trainer, spikes, mem_out, bptt, y


def test_esd_rtrl_updates():
    rows, checks = [], {}
    for kind in ("fc_snn", "r_snn"):
        net, trainer, spikes, mem_out, bptt, y = _train(kind)
        out_name = "synapses.1.weight" if kind == "fc_snn" else "fc_out.weight"
        w_out = dict(net.named_parameters())[out_name]
        beta_out = float(net.out_beta)
        ref_out = _output_reference(w_out.detach(), beta_out, spikes, mem_out, y)
        cos_out = _cosine(w_out.grad, ref_out)
        rows.append(f"{kind}: output weights vs autograd: cosine {cos_out:.4f}, norm {float(w_out.grad.norm()):.4f}")
        checks[f"{kind}: the hidden layer spikes (the check is not vacuous)"] = bool(torch.stack(spikes).sum() > 0)
        checks[f"{kind}: output weights: cosine with autograd >= 0.99"] = cos_out >= 0.99
        for name, p in net.named_parameters():
            norm = float(p.grad.norm())
            rows.append(f"{kind}: {name}: update norm {norm:.2e}")
            checks[f"{kind}: {name}: non-zero update"] = norm > 0.0
            if name != out_name:
                ref = bptt[name]
                cos = _cosine(p.grad, ref)
                rows.append(f"{kind}: {name} vs BPTT: cosine {cos:.4f}, norm ratio {float(p.grad.norm() / ref.norm()):.2e}")
                checks[f"{kind}: {name}: positive cosine with BPTT"] = cos > 0.0
    show(
        "ES-D-RTRL updates",
        f"make test-tr1-esd-rtrl\nfc_snn and r_snn, in {N_IN}, hidden [{N_HID}], T={T}, batch {B}, subtract reset",
        {"numbers": rows},
        checks,
    )


def test_hidden_jacobian_follows_the_reset():
    from trainers import TRAINER_REGISTRY

    net = _build("fc_snn")
    trainer = TRAINER_REGISTRY["esd_rtrl"](network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False)
    neuron = net.neurons[0]
    z_prev = torch.tensor([[0.0, 1.0]])
    beta = float(neuron.beta)
    subtract = trainer._hidden_jacobian_diag(z_prev, neuron)
    neuron.reset_mechanism = "zero"
    zero = trainer._hidden_jacobian_diag(z_prev, neuron)
    show(
        "ES-D-RTRL state Jacobian",
        "make test-tr1-esd-rtrl\nfc_snn hidden neuron, z_prev = [0, 1]",
        {"numbers": [f"subtract: {subtract.tolist()}", f"zero: {zero.tolist()}", f"beta {beta}"]},
        {
            "subtract reset: beta for every neuron": bool(torch.allclose(subtract, torch.full_like(subtract, beta))),
            "zero reset: beta (1 - z_prev)": bool(torch.allclose(zero, beta * (1.0 - z_prev))),
        },
    )
