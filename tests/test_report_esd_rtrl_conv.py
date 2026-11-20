"""Report: ES-D-RTRL trains a ConvSNN with any number of blocks (the medium default and the small preset).
CPU only, seconds.

Run with ``make test-esd-rtrl-conv``.

Seam: ``ESDRTRLTrainer`` built on ``NETWORK_REGISTRY["conv_snn"]`` (default = medium, 4 blocks, the first without pooling;
``preset="small"``, 2 pooled blocks), ``train_sample`` with ``use_optimizer=False`` so the gradients stay in ``.grad``.
References: (1) every weight gets a non-zero update and a positive cosine with BPTT on a copy of the net;
(2) the conv weight gradient from the presynaptic trace (Eq. 6) equals ``torch.autograd`` of the conv block's
pre-activation (conv -> pool) when the trace is the instantaneous input, on the same learning signal.
"""

import copy

import torch
import torch.nn.functional as F

from show import seed, show

T, B, C = 6, 3, 4
CASES = {"medium (default)": ((2, 8, 8), {}), "small": ((1, 16, 16), {"preset": "small"})}


def _cosine(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def _build(in_shape, kw):
    from networks import NETWORK_REGISTRY

    seed(0)
    # Default init with threshold 0.1: every block spikes and 12-30% of the neurons sit inside the surrogate's window,
    # so the checks are not vacuous (all-positive weights saturate every membrane far above it, surrogate 0).
    return NETWORK_REGISTRY["conv_snn"](in_shape=in_shape, num_classes=C, threshold=0.1, **kw)


def _bptt(net, x, y):
    twin = copy.deepcopy(net)
    twin.reset()
    loss, spikes = 0.0, []
    for t in range(T):
        spk_rec, mem_rec = twin(x[t])
        spikes.append([float(s.detach().sum()) for s in spk_rec[:-1]])
        loss = loss + F.cross_entropy(mem_rec[-1], y)
    grads = torch.autograd.grad(loss, list(twin.parameters()))
    return dict(zip([n for n, _ in twin.named_parameters()], grads)), spikes


def test_esd_rtrl_trains_conv_presets():
    from trainers import TRAINER_REGISTRY

    rows, checks = [], {}
    for label, (in_shape, kw) in CASES.items():
        net = _build(in_shape, kw)
        x = torch.rand(T, B, *in_shape)
        y = torch.randint(0, C, (B,))
        bptt, spikes = _bptt(net, x, y)
        trainer = TRAINER_REGISTRY["esd_rtrl"](network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False)
        trainer.train_sample(x, y)
        checks[f"{label}: {net.n_blocks} blocks, each spikes"] = all(
            sum(step[i] for step in spikes) > 0 for i in range(net.n_blocks)
        )
        for name, p in net.named_parameters():
            cos = _cosine(p.grad, bptt[name])
            rows.append(f"{label}: {name}: update norm {float(p.grad.norm()):.2e}, cosine with BPTT {cos:.3f}")
            checks[f"{label}: {name}: non-zero update"] = float(p.grad.norm()) > 0.0
            checks[f"{label}: {name}: positive cosine with BPTT"] = cos > 0.0
    show(
        "ES-D-RTRL on ConvSNN",
        f"make test-esd-rtrl-conv\nconv_snn medium on {CASES['medium (default)'][0]}, small on {CASES['small'][0]}; "
        f"T={T}, batch {B}, threshold 0.1",
        {"numbers": rows},
        checks,
    )


def test_conv_trace_gradient_matches_autograd_on_the_instant_input():
    from trainers import TRAINER_REGISTRY

    rows, checks = [], {}
    for label, (in_shape, kw) in CASES.items():
        net = _build(in_shape, kw)
        trainer = TRAINER_REGISTRY["esd_rtrl"](network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False)
        net.reset()
        layers = trainer._forward_step_layers(torch.rand(B, *in_shape))
        for layer in layers[:-1]:
            signal = torch.randn_like(layer.preact)
            got = trainer._compute_synapse_grad(layer, grad_output=signal, eps_x=layer.syn_input.detach())
            ref = torch.autograd.grad(layer.preact, layer.synapse.weight, grad_outputs=signal, retain_graph=True)[0]
            err = float((got - ref).abs().max() / ref.abs().max())
            rows.append(f"{label}: {layer.name} (pool: {layer.preact.shape != layer.conv_out.shape}): max rel. error {err:.1e}")
            checks[f"{label}: {layer.name}: trace gradient = autograd"] = err < 1e-5
    show(
        "ES-D-RTRL conv gradient",
        "make test-esd-rtrl-conv\none step; eps_x = the instantaneous input, random learning signal at the pre-activation",
        {"numbers": rows},
        checks,
    )
