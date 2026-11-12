"""Report for the neuron-swap networks (neuron-types plan, phase 2). CPU only, a few seconds.

Run with ``make test-neuron-swap-nets``.

Seam: ``NETWORK_REGISTRY["r_snn_swap"]`` / ``["conv_snn_swap"]`` against ``r_snn`` / ``conv_snn``, tiny
networks, random binary input. With ``neuron="lif"`` the swap network must be the original, bit for bit.
"""

import pytest
import torch

from progress import track
from show import seed, show

T, BATCH = 15, 4
RC = dict(in_shape=(20,), num_classes=4, hidden_sizes=[8])
CONV = dict(in_shape=(2, 16, 16), num_classes=4, preset="small")
# (swap network, original, its arguments, neuron -> neuron arguments)
NETS = {
    "rc": ("r_snn_swap", "r_snn", RC, {"ralif": dict(tau_a=20.0, beta_a=0.07), "rsynaptic": dict(alpha=0.9)}),
    "conv": ("conv_snn_swap", "conv_snn", CONV, {
        "alif": dict(tau_a=10.0, beta_a=0.07), "synaptic": dict(alpha=0.9), "alpha": dict(alpha=0.95, beta=0.85)}),
}
STATE = ("mem", "syn", "syn_exc", "syn_inh", "spk", "b")  # neuron state buffers (not beta, threshold, ...)


def _build(name, **kwargs):
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY[name](**kwargs)


def _input(net):
    return (torch.rand(T, BATCH, *net.in_shape) < 0.4).float()


def _strong(net):
    """Scale every weight so a tiny random network fires; keeps the checks from being vacuous."""
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(3.0)


def _run(net, x):
    """Step the network over x [T, B, ...]; return every spk/mem entry, pre_reset_mem and logits."""
    net.reset()
    spk, mem, pre = [], [], []
    for t in range(x.shape[0]):
        s, m = net(x[t])
        spk += s
        mem += m
        pre += [p for p in getattr(net, "pre_reset_mem", [])]
    return spk, mem, pre, net.logits()


def _hidden_spikes(net, x) -> int:
    with torch.no_grad():
        spk, _, _, _ = _run(net, x)
    return int(sum(s.sum() for s in spk[:-1]))  # all but the head


def _same_as_original(kind):
    swap_name, orig_name, args, _ = NETS[kind]
    seed(0)
    orig = _build(orig_name, **args)
    _strong(orig)
    swap = _build(swap_name, **args, neuron="lif")
    keys_equal = set(orig.state_dict()) == set(swap.state_dict())
    swap.load_state_dict(orig.state_dict())
    x = _input(orig)
    out_o, out_s = _run(orig, x), _run(swap, x)
    out_o[3].sum().backward()
    out_s[3].sum().backward()
    equal_lists = lambda a, b: all(torch.equal(p, q) for p, q in zip(a, b)) and len(a) == len(b)
    return dict(
        keys_equal=keys_equal,
        spikes=equal_lists(out_o[0], out_s[0]),
        mems=equal_lists(out_o[1], out_s[1]),
        pre=equal_lists(out_o[2], out_s[2]),
        logits=torch.equal(out_o[3], out_s[3]),
        grads=all(torch.equal(po.grad, ps.grad) for po, ps in zip(orig.parameters(), swap.parameters())),
        n_hidden_spikes=int(sum(s.sum() for s in out_o[0][:-1])),
    )


def test_swap_lif_matches_original():
    results = {kind: _same_as_original(kind) for kind in track(NETS, label="networks", total=len(NETS))}
    show(
        "swap network, neuron=lif",
        f"make test-neuron-swap-nets\nr_snn_swap vs r_snn (RC {RC}), conv_snn_swap vs conv_snn (Conv {CONV}); "
        f"weights x3, random binary input [T={T}, B={BATCH}], weights loaded from the original",
        {"numbers": [f"{kind}: {r}" for kind, r in results.items()]},
        {
            f"{kind}: state_dict keys match exactly": r["keys_equal"] for kind, r in results.items()
        } | {
            f"{kind}: spk_rec, mem_rec, pre_reset_mem, logits equal (torch.equal)":
                r["spikes"] and r["mems"] and r["pre"] and r["logits"] for kind, r in results.items()
        } | {
            f"{kind}: weight gradients equal after one BPTT backward": r["grads"] for kind, r in results.items()
        } | {
            f"{kind}: the hidden layers spike (the check is not vacuous)": r["n_hidden_spikes"] > 0
            for kind, r in results.items()
        },
    )


def test_swap_every_neuron_steps():
    rows, checks = [], {}
    for kind, (swap_name, _, args, neurons) in NETS.items():
        seed(0)
        lif = _build(swap_name, **args, neuron="lif")
        x = _input(lif)
        lif_shapes = [tuple(t.shape) for t in _run(lif, x)[0] + _run(lif, x)[1]]
        for neuron, extra in neurons.items():
            net = _build(swap_name, **args, neuron=neuron, **extra)
            _strong(net)
            shapes = [tuple(t.shape) for t in _run(net, x)[0] + _run(net, x)[1]]
            spikes = _hidden_spikes(net, x)
            net.reset()
            leftover = max(float(b.abs().max()) for module in net.modules() for n, b in module.named_buffers(recurse=False)
                           if n in STATE and b.numel())
            rows.append(f"{kind}/{neuron}: hidden spikes {spikes}, state after reset() max |.| = {leftover}")
            checks[f"{kind}/{neuron}: same output shapes as lif"] = shapes == lif_shapes
            checks[f"{kind}/{neuron}: hidden spikes for a strong input"] = spikes > 0
            checks[f"{kind}/{neuron}: reset() zeroes all state"] = leftover == 0.0
    show("swap network, every neuron", f"make test-neuron-swap-nets\nevery (network, neuron) pair, {T} steps, weights x3",
         {"numbers": rows}, checks)


def test_swap_rejects_bad_args():
    cases = {
        "unknown neuron name": ("r_snn_swap", RC, dict(neuron="lapicque")),
        "ralif without tau_a": ("r_snn_swap", RC, dict(neuron="ralif", beta_a=0.07)),
        "alpha given with neuron=lif": ("r_snn_swap", RC, dict(neuron="lif", alpha=0.9)),
        "conv: unknown neuron name": ("conv_snn_swap", CONV, dict(neuron="rsynaptic")),
        "conv: synaptic without alpha": ("conv_snn_swap", CONV, dict(neuron="synaptic")),
        "conv: tau_a given with neuron=synaptic": ("conv_snn_swap", CONV, dict(neuron="synaptic", alpha=0.9, tau_a=5.0)),
        "conv: alpha not above beta (snnTorch's own error)": ("conv_snn_swap", CONV, dict(neuron="alpha", alpha=0.8, beta=0.9)),
    }
    raised = {}
    for label, (name, args, extra) in cases.items():
        try:
            _build(name, **args, **extra)
            raised[label] = False
        except ValueError:
            raised[label] = True
    show("swap network, bad arguments", "make test-neuron-swap-nets\nbuilding with wrong neuron arguments",
         {"numbers": [f"{k}: ValueError={v}" for k, v in raised.items()]},
         {f"{k} -> ValueError": v for k, v in raised.items()})
