"""Report for TR6: OSTTP's recurrent eligibility is the diagonal RTRL one, its surrogate sits at the pre-reset membrane, and its
output update is exact on the integrator head. CPU only, seconds.

Run with ``make test-tr6-osttp``.

Seam: ``OSTTPTrainer.train_sample`` on a tiny one-hidden-layer ``r_snn`` (dense recurrent matrix H of norm ~0.3, subtract reset),
the weight updates read through ``_apply_update``. References written in the test, from the spikes, membranes and learning signals
the network and trainer really produced: (1) hidden eligibility by diagonal RTRL, e_i = psi_i * eps_i with
eps_i^t = beta eps_i^{t-1} + x^t + (H_ii - theta) e_i^{t-1}, psi at ``network.pre_reset_mem``; (2) the output weight gradient by
autograd of sum_t L_t . mem_out_t with L_t = mem_out_t - y* detached.
"""

import torch
import torch.nn.functional as F

from show import seed, show

T, B, C, N_IN, N_HID = 6, 4, 3, 6, 8


def _cosine(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def _run_trainer():
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    seed(0)
    net = NETWORK_REGISTRY["r_snn"](in_shape=(N_IN,), num_classes=C, hidden_sizes=[N_HID], reset_mechanism="subtract")
    with torch.no_grad():
        net.input_layers[0].weight.abs_().mul_(2.0)  # strong drive: some hidden neurons spike
        H = net.recurrent_layers[0].recurrent.weight
        H.copy_(torch.randn(N_HID, N_HID))
        H.mul_(0.3 / H.norm())
    trainer = TRAINER_REGISTRY["osttp"](
        network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False
    )
    x = torch.rand(T, B, N_IN) + 0.5
    y = torch.randint(0, C, (B,))

    record = []  # per step: hidden spikes, pre-reset and post-reset membrane, output membrane
    real_forward = net.forward

    def recording_forward(inp):
        spk_rec, mem_rec = real_forward(inp)
        record.append(
            {
                "spk": spk_rec[0].detach(),
                "pre": net.pre_reset_mem[0].detach(),
                "mem": mem_rec[0].detach(),
                "out": mem_rec[-1].detach(),
            }
        )
        return spk_rec, mem_rec

    net.forward = recording_forward
    emitted = {}
    trainer._apply_update = lambda layer, g, rec_w, g_r: emitted.update({id(layer): (g.clone(), None if g_r is None else g_r.clone())})
    trainer.train_sample(x, y)
    return net, trainer, x, y, record, emitted


def _hidden_reference(net, trainer, x, y, record, psi_membrane):
    """Diagonal RTRL by hand for W (input) and H (recurrent) of the hidden layer."""
    beta, theta = trainer.layer_decay[0], trainer.layer_threshold[0]
    h_diag = net.recurrent_layers[0].recurrent.weight.detach().diag()
    y_star = F.one_hot(y, C).float()
    L = y_star @ trainer._get_fb(0)  # same DRTP signal every step
    eps_w = torch.zeros(B, N_HID, N_IN)
    eps_h = torch.zeros(B, N_HID, N_HID)
    e_w = torch.zeros_like(eps_w)
    e_h = torch.zeros_like(eps_h)
    dw = torch.zeros(N_HID, N_IN)
    dh = torch.zeros(N_HID, N_HID)
    prev_spk = torch.zeros(B, N_HID)
    for t in range(T):
        coef = (h_diag - theta).view(1, -1, 1)
        v = record[t][psi_membrane]
        psi = (1.0 - torch.tanh(v - theta).pow(2)).unsqueeze(-1)
        eps_w = beta * eps_w + x[t].unsqueeze(1) + coef * e_w
        eps_h = beta * eps_h + prev_spk.unsqueeze(1) + coef * e_h
        e_w, e_h = psi * eps_w, psi * eps_h
        dw += torch.einsum("bi,bij->ij", L, e_w)
        dh += torch.einsum("bi,bij->ij", L, e_h)
        prev_spk = record[t]["spk"]
    return dw / B, dh / B


def _output_reference(net, y, record):
    y_star = F.one_hot(y, C).float()
    w_out = net.fc_out.weight
    beta_out = float(net.lif_out.beta)
    mem = torch.zeros(B, C)
    surrogate = 0.0
    for t in range(T):
        signal = record[t]["out"] - y_star
        hidden = record[t]["spk"]
        mem = beta_out * mem + hidden @ w_out.T
        surrogate = surrogate + (signal * mem).sum()
    return torch.autograd.grad(surrogate, w_out)[0] / B


def test_osttp_recurrent_and_output_updates():
    net, trainer, x, y, record, emitted = _run_trainer()
    dw, dh = emitted[id(trainer.linear_layers[0])]
    d_out, _ = emitted[id(trainer.linear_layers[1])]

    ref_w, ref_h = _hidden_reference(net, trainer, x, y, record, "pre")
    stale_w, _ = _hidden_reference(net, trainer, x, y, record, "mem")
    ref_out = _output_reference(net, y, record)
    spiking = torch.stack([r["spk"] for r in record]).sum() > 0

    cos_w, cos_h, cos_out = _cosine(dw, ref_w), _cosine(dh, ref_h), _cosine(d_out, ref_out)
    show(
        "OSTTP updates vs references",
        f"make test-tr6-osttp\nr_snn in {N_IN}, hidden [{N_HID}], |H| 0.3, T={T}, batch {B}, subtract reset",
        {
            "numbers": [
                f"hidden input weights vs diagonal RTRL: cosine {cos_w:.4f}",
                f"hidden recurrent weights vs diagonal RTRL: cosine {cos_h:.4f}",
                f"hidden input weights vs RTRL with psi at post-reset membrane: cosine {_cosine(dw, stale_w):.4f}",
                f"output weights vs autograd: cosine {cos_out:.4f}, norm {float(d_out.norm()):.4f}",
            ]
        },
        {
            "the hidden layer spikes (the check is not vacuous)": bool(spiking),
            "hidden input weights: cosine with diagonal RTRL >= 0.99": cos_w >= 0.99,
            "hidden input weights: closer to RTRL at pre-reset psi than at post-reset psi": cos_w > _cosine(dw, stale_w),
            "hidden recurrent weights: cosine with diagonal RTRL >= 0.99": cos_h >= 0.99,
            "output weights: non-zero update": float(d_out.norm()) > 0.0,
            "output weights: cosine with autograd >= 0.99": cos_out >= 0.99,
        },
    )
