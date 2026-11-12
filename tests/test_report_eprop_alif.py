"""Report for E-prop on the adaptive neuron (neuron-types plan, phase 4). CPU only, a few seconds.

Run with ``make test-eprop-alif``.

Seam: ``trainers.eprop_trainer.alif_eligibility_step`` (Bellec et al. 2020, Eqs. 24-25) against autograd on a
hand-built ALIF neuron, and ``EpropTrainer.train_sample`` on ``r_snn_swap`` (``ralif``) against ``r_snn`` (LIF).
"""

import math

import torch

from progress import track
from show import seed, show

T = 20
ALPHA, V_TH, GAMMA = 0.9, 1.0, 0.3


class _Spike(torch.autograd.Function):
    """Heaviside forward, e-prop pseudo-derivative backward: ψ = γ/v_th · max(0, 1 − |v − A| / v_th)."""

    @staticmethod
    def forward(ctx, v_minus_a):
        ctx.save_for_backward(v_minus_a)
        return (v_minus_a > 0).to(v_minus_a.dtype)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * (GAMMA / V_TH) * torch.clamp(1.0 - x.abs() / V_TH, min=0.0)


def test_eprop_alif_without_adaptation_equals_lif():
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    seed(0)
    args = dict(in_shape=(20,), num_classes=4, hidden_sizes=[8])
    lif = NETWORK_REGISTRY["r_snn"](**args)
    with torch.no_grad():
        for p in lif.parameters():
            p.mul_(5.0)  # make the tiny network fire
    swap = NETWORK_REGISTRY["r_snn_swap"](**args, neuron="ralif", tau_a=20.0, beta_a=0.0)
    swap.load_state_dict(lif.state_dict())
    data = (torch.rand(T, 4, 20) < 0.5).float()
    target = torch.randint(0, 4, (4,))
    weights = {}
    for name, net in (("lif", lif), ("ralif", swap)):
        trainer = TRAINER_REGISTRY["eprop"](network=net, lr=1e-2, batch_size=4, update_schedule="batch", use_optimizer=False)
        trainer.train_sample(data, target)
        weights[name] = [net.input_layers[0].weight, net.recurrent_layers[0].recurrent.weight, net.fc_out.weight]
    equal = [torch.equal(a, b) for a, b in zip(weights["lif"], weights["ralif"])]
    with torch.no_grad():
        lif.reset()
        n_spikes = sum(int(lif(data[t])[0][0].sum()) for t in range(T))
    show(
        "E-prop ALIF, beta_a = 0",
        f"make test-eprop-alif\nr_snn (LIF) vs r_snn_swap (ralif, beta_a=0), same weights, one train_sample, batch update, no optimizer, T={T}",
        {"numbers": [f"hidden spikes (LIF) {n_spikes}", f"weights equal after the update: input, recurrent, output = {equal}"]},
        {
            "input, recurrent and output weights equal after one update (torch.equal)": all(equal),
            "the hidden layer fires (the check is not vacuous)": n_spikes > 0,
        },
    )


def test_alif_eligibility_matches_autograd():
    from trainers.eprop_trainer import alif_eligibility_step

    seed(0)
    n_pre, beta_a = 3, 0.4
    rho = math.exp(-1.0 / 10.0)
    x = (torch.rand(T, n_pre, dtype=torch.float64) < 0.5).to(torch.float64)
    w = (torch.randn(n_pre, dtype=torch.float64) * 0.8).requires_grad_()

    # The reference: v, b, z by hand with autograd. The pseudo-derivative is z's backward; the reset
    # term is detached; only this neuron's own v and b carry dependencies (e_ji = dz_j/dW_ji).
    v = torch.zeros((), dtype=torch.float64)
    b = torch.zeros((), dtype=torch.float64)
    z_prev, a_prev = torch.zeros((), dtype=torch.float64), torch.tensor(V_TH, dtype=torch.float64)
    autograd_e, v_rec, a_rec, z_rec = [], [], [], []
    for t in range(T):
        v = ALPHA * v + w @ x[t] - (z_prev * a_prev).detach()
        a = V_TH + beta_a * b
        z = _Spike.apply(v - a)
        autograd_e.append(torch.autograd.grad(z, w, retain_graph=True)[0])
        v_rec.append(v.detach()), a_rec.append(a.detach()), z_rec.append(float(z))
        b = rho * b + z
        z_prev, a_prev = z, a

    # The trainer's recursion
    eps_v = torch.zeros(1, n_pre, dtype=torch.float64)
    eps_a = torch.zeros(1, 1, n_pre, dtype=torch.float64)
    trainer_e, differs_from_lif = [], False
    for t in track(range(T), label="eligibility steps", total=T):
        eps_v = ALPHA * eps_v + x[t].unsqueeze(0)
        psi = ((GAMMA / V_TH) * torch.clamp(1.0 - (v_rec[t] - a_rec[t]).abs() / V_TH, min=0.0)).reshape(1, 1)
        e, eps_a = alif_eligibility_step(psi, eps_v, eps_a, rho, beta_a)
        trainer_e.append(e[0, 0])
        differs_from_lif |= not torch.allclose(e, psi.unsqueeze(2) * eps_v.unsqueeze(1))  # the LIF form ψ·ε_v
    worst = max(float((a - b_).abs().max()) for a, b_ in zip(autograd_e, trainer_e))
    show(
        "ALIF eligibility vs autograd",
        f"make test-eprop-alif\none ALIF neuron, {n_pre} presynaptic inputs, T={T}, beta_a={beta_a}, rho={rho:.4f}, float64",
        {
            "in": ["presynaptic spikes  " + "".join(str(int(v_)) for v_ in x[:, 0].tolist())],
            "out": [f"neuron spikes      {''.join(str(int(s)) for s in z_rec)}"],
            "numbers": [f"largest |autograd - eligibility| over all steps and weights  {worst:.2e}"],
        },
        {
            "e_ji from alif_eligibility_step equals d z_t / d W at every step (1e-6)": worst < 1e-6,
            "the neuron spikes and e differs from the LIF form ψ·ε_v (adaptation is exercised)": sum(z_rec) > 0 and differs_from_lif,
            "some e_ji is nonzero (the check is not vacuous)": any(float(e.abs().max()) > 0 for e in autograd_e),
        },
    )
