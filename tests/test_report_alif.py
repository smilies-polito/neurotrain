"""Report for the adaptive LIF neurons (ALIF, RALIF), CPU only, a few seconds.

Run with ``make test-alif``.

Seam: ``networks.neurons.ALIF`` / ``RALIF`` against snnTorch's own ``Leaky`` / ``RLeaky`` built the way
``conv_snn`` / ``r_snn`` build them, and against the hand formula of Bellec et al. 2020 (Eqs. 8-10).
"""

import math

import snntorch as snn
import torch
import torch.nn as nn

from networks._components import build_spike_grad
from networks.neurons import ALIF, RALIF
from progress import track
from show import seed, show, sparkline

T, BATCH, N = 30, 4, 16
BETA, THRESHOLD, TAU_A = 0.9, 1.0, 20.0


def _run(neuron, x):
    """Step the neuron over x [T, B, N]; return spikes, membranes (lists) and the summed-membrane input gradient."""
    x = x.clone().requires_grad_(True)
    spks, mems = [], []
    for t in range(x.shape[0]):
        spk, mem = neuron(x[t])
        spks.append(spk)
        mems.append(mem)
    torch.stack(mems).sum().backward()
    return spks, mems, x.grad


def _same(a, b) -> bool:
    return all(torch.equal(p, q) for p, q in zip(a, b))


def test_alif_matches_leaky_without_adaptation():
    seed(0)
    grad = build_spike_grad("fast_sigmoid")
    x = torch.rand(T, BATCH, N) * 1.2
    alif = ALIF(BETA, THRESHOLD, grad, tau_a=TAU_A, beta_a=0.0)
    leaky = snn.Leaky(beta=BETA, threshold=THRESHOLD, spike_grad=grad, init_hidden=True, output=True)
    spk_a, mem_a, grad_a = _run(alif, x)
    spk_l, mem_l, grad_l = _run(leaky, x)
    n_spikes = int(sum(s.sum() for s in spk_l))
    show(
        "ALIF = Leaky",
        f"make test-alif\nALIF(beta_a=0) vs snn.Leaky, input [T={T}, B={BATCH}, {N}], seed 0",
        {
            "in": [f"input uniform [0, 1.2), shape [{T}, {BATCH}, {N}]"],
            "out": [f"spikes over the run  {n_spikes}", "first neuron, membrane  " + sparkline([m[0, 0].item() for m in mem_l])],
        },
        {
            "spikes equal at every step (torch.equal)": _same(spk_a, spk_l),
            "membrane equal at every step (torch.equal)": _same(mem_a, mem_l),
            "input gradients equal after sum(mem).backward()": torch.equal(grad_a, grad_l),
            "the input fires (the check is not vacuous)": n_spikes > 0,
        },
    )


def test_ralif_matches_rleaky_without_adaptation():
    seed(0)
    grad = build_spike_grad("fast_sigmoid")
    x = torch.rand(T, BATCH, N) * 1.2
    ralif = RALIF(BETA, THRESHOLD, grad, linear_features=N, tau_a=TAU_A, beta_a=0.0)
    rleaky = snn.RLeaky(
        beta=BETA, linear_features=N, threshold=THRESHOLD, spike_grad=grad, all_to_all=True,
        learn_recurrent=True, reset_delay=False, reset_mechanism="subtract", init_hidden=True, output=True,
    )
    rleaky.recurrent = nn.Linear(N, N, bias=False)  # as r_snn does (NET3)
    rleaky.recurrent.weight.data.copy_(ralif.recurrent.weight.data)
    spk_a, mem_a, grad_a = _run(ralif, x)
    spk_r, mem_r, grad_r = _run(rleaky, x)
    n_spikes = int(sum(s.sum() for s in spk_r))
    show(
        "RALIF = RLeaky",
        f"make test-alif\nRALIF(beta_a=0) vs snn.RLeaky built as r_snn builds it, input [T={T}, B={BATCH}, {N}], seed 0",
        {
            "in": [f"input uniform [0, 1.2), shape [{T}, {BATCH}, {N}]; recurrent weight copied"],
            "out": [f"spikes over the run  {n_spikes}"],
        },
        {
            "spikes equal at every step (torch.equal)": _same(spk_a, spk_r),
            "membrane equal at every step (torch.equal)": _same(mem_a, mem_r),
            "input gradients equal": torch.equal(grad_a, grad_r),
            "recurrent weight gradients equal": torch.equal(ralif.recurrent.weight.grad, rleaky.recurrent.weight.grad),
            "the input fires (the check is not vacuous)": n_spikes > 0,
        },
    )


def test_alif_threshold_adapts():
    grad = build_spike_grad("fast_sigmoid")
    beta_a = 0.5
    rho = math.exp(-1.0 / TAU_A)

    # One strong pulse, then silence: A rises by beta_a after the spike, then decays by rho per step.
    neuron = ALIF(BETA, THRESHOLD, grad, tau_a=TAU_A, beta_a=beta_a)
    drive = [torch.full((1, 1), 1.5)] + [torch.zeros(1, 1)] * 12
    spikes, thresholds = [], []
    for current in drive:
        spk, _ = neuron(current)
        spikes.append(float(spk))
        thresholds.append(float(neuron.adaptive_threshold))
    b, expected = 0.0, []
    for z in spikes:
        expected.append(THRESHOLD + beta_a * b)  # b before this step's spike
        b = rho * b + z
    excess = [a - THRESHOLD for a in thresholds]
    decay_ratios = [excess[t + 1] / excess[t] for t in range(1, len(excess) - 1)]

    # Constant drive: a stronger adaptation fires less.
    def rate(beta_a_):
        n = ALIF(BETA, THRESHOLD, grad, tau_a=TAU_A, beta_a=beta_a_)
        return sum(float(n(torch.full((1, 1), 1.3))[0]) for _ in range(60)) / 60

    rate_plain, rate_adapt = rate(0.0), rate(1.0)
    show(
        "ALIF threshold",
        f"make test-alif\nALIF(beta=0.9, v_th=1, tau_a={TAU_A}, beta_a={beta_a}): one pulse then silence; "
        "constant drive 1.3 for 60 steps",
        {
            "in": ["current  1.5 at step 0, then 0 for 12 steps"],
            "out": [
                "spikes     " + " ".join(f"{s:.0f}" for s in spikes),
                "A_t        " + " ".join(f"{a:.3f}" for a in thresholds),
            ],
            "numbers": [f"decay ratio of A - v_th per silent step  {decay_ratios[0]:.6f} (rho = {rho:.6f})",
                        f"rate, beta_a = 0 / 1.0  {rate_plain:.3f} / {rate_adapt:.3f}"],
        },
        {
            "A_t equals v_th + beta_a * b_t from the hand recursion (1e-6)": max(abs(a - e) for a, e in zip(thresholds, expected)) < 1e-6,
            "A rises by beta_a on the step after the spike": abs(thresholds[1] - thresholds[0] - beta_a) < 1e-6,
            "A - v_th decays by rho per silent step (1e-6)": all(abs(r - rho) < 1e-6 for r in decay_ratios),
            "firing rate with beta_a = 1.0 is lower than with beta_a = 0": rate_adapt < rate_plain,
        },
    )


def test_ralif_pre_reset_mem():
    seed(0)
    grad = build_spike_grad("fast_sigmoid")
    ralif = RALIF(BETA, THRESHOLD, grad, linear_features=N, tau_a=TAU_A, beta_a=0.5)
    x = torch.rand(T, BATCH, N) * 1.5
    fired_ok, diff_ok, n_spikes = True, True, 0
    with torch.no_grad():
        for t in track(range(T), label="ralif steps", total=T):
            spk, mem = ralif(x[t])
            a_t, pre = ralif.adaptive_threshold, ralif.pre_reset_mem
            fired_ok &= bool((pre[spk > 0] >= a_t[spk > 0] - 1e-6).all())
            diff_ok &= bool(torch.allclose(pre - mem, (spk - ralif.reset) * a_t, atol=1e-6))
            n_spikes += int(spk.sum())
    show(
        "RALIF pre-reset membrane",
        f"make test-alif\nRALIF(beta_a=0.5) input [T={T}, B={BATCH}, {N}] uniform [0, 1.5), seed 0",
        {"out": [f"spikes over the run  {n_spikes}"]},
        {
            "where a neuron spiked, pre_reset_mem >= adaptive_threshold (1e-6)": fired_ok,
            "pre_reset_mem - mem == (spk - reset) * adaptive_threshold (1e-6)": diff_ok,
            "the input fires (the check is not vacuous)": n_spikes > 0,
        },
    )
