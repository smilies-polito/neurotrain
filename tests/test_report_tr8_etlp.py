"""Report for TR8: ETLP's recurrent eligibility at step t uses the spikes of step t-1. CPU only, seconds.

Run with ``make test-tr8-etlp``.

Seam: ``ETLPTrainer.train_sample`` on a tiny ``r_snn`` whose hidden spikes and membrane are scripted
(one spike at t=0, membrane at threshold so the surrogate is non-zero); the recurrent gradient emitted at each step is read.
"""

import torch

from show import seed, show

T, B, C, N_IN, N_HID = 4, 3, 3, 6, 4


def test_recurrent_eligibility_uses_previous_spike():
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    seed(0)
    net = NETWORK_REGISTRY["r_snn"](in_shape=(N_IN,), num_classes=C, hidden_sizes=[N_HID])
    trainer = TRAINER_REGISTRY["etlp"](
        network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False
    )
    real_forward = net.forward
    step = {"t": 0}

    def scripted_forward(x):
        spk_rec, mem_rec = real_forward(x)
        spk_rec[0] = torch.full_like(spk_rec[0], 1.0 if step["t"] == 0 else 0.0)  # one spike, at t=0
        mem_rec[0] = torch.full_like(mem_rec[0], trainer.layer_threshold[0])  # psi > 0
        net.pre_reset_mem[0] = mem_rec[0]  # psi is read at the pre-reset membrane (B8)
        step["t"] += 1
        return spk_rec, mem_rec

    net.forward = scripted_forward
    rec_grads = []
    rec_weight = trainer.rec_weights[0]
    trainer._emit = lambda p, g, pending: rec_grads.append(g.clone()) if p is rec_weight else None

    trainer.train_sample(torch.rand(T, B, N_IN), torch.randint(0, C, (B,)))

    norms = [float(g.abs().sum()) for g in rec_grads]
    beta = trainer.layer_decay[0]
    show(
        "ETLP recurrent eligibility",
        f"make test-tr8-etlp\nr_snn in {N_IN}, hidden [{N_HID}], T={T}, a hidden spike only at t=0, update_rate 1000 Hz",
        {"numbers": [f"|recurrent gradient| at t=0..{T - 1}: {[round(n, 4) for n in norms]}"]},
        {
            "t=0: no recurrent gradient (the spike z^0 is not yet a presynaptic input)": norms[0] == 0.0,
            "t=1: the spike of t=0 appears": norms[1] > 0.0,
            "t=2: the trace decays by beta": abs(norms[2] - beta * norms[1]) < 1e-6 * max(norms[1], 1.0),
        },
    )
