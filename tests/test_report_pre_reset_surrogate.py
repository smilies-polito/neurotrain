"""Report: ETLP and OSTL take the surrogate at the membrane before the reset on ``r_snn``. CPU only, seconds.

Run with ``make test-pre-reset-surrogate``.

Seam: ``train_sample`` on a tiny one-hidden-layer ``r_snn`` with a strong input (some neurons spike). The membrane each
trainer feeds its surrogate (ETLP: the ``_surrogate`` argument; OSTL: h' read from the ``_compute_jacobian`` argument of the
next step) is compared with ``network.pre_reset_mem[0]`` and with the post-reset ``mem_rec[0]``. An ``fc_snn`` is checked to
keep using ``mem_rec``.
"""

import torch

from show import seed, show

T, B, C, N_IN, N_HID = 3, 4, 3, 6, 8


def _build(trainer_name, network_name):
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    seed(0)
    net = NETWORK_REGISTRY[network_name](in_shape=(N_IN,), num_classes=C, hidden_sizes=[N_HID])
    for p in net.parameters():
        p.data.abs_().mul_(3.0)  # strong drive: some hidden neurons spike
    trainer = TRAINER_REGISTRY[trainer_name](
        network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False
    )
    steps = []
    real_forward = net.forward

    def recording_forward(x):
        spk_rec, mem_rec = real_forward(x)
        pre = getattr(net, "pre_reset_mem", None)
        steps.append({"spk": spk_rec[0].detach(), "mem": mem_rec[0].detach(), "pre": pre[0].detach() if pre else None})
        return spk_rec, mem_rec

    net.forward = recording_forward
    return net, trainer, steps


def _run(trainer):
    trainer.train_sample(torch.rand(T, B, N_IN) + 1.0, torch.randint(0, C, (B,)))


def _etlp_membrane(network_name):
    net, trainer, steps = _build("etlp", network_name)
    seen = []
    real_surrogate = trainer._surrogate

    def recording_surrogate(mem, thresh):
        seen.append(mem.detach())
        return real_surrogate(mem, thresh)

    trainer._surrogate = recording_surrogate
    _run(trainer)
    return seen[0], steps[0], trainer  # first call: step 0, hidden layer


def _ostl_h_prime(network_name):
    net, trainer, steps = _build("ostl", network_name)
    seen = []
    real_jacobian = trainer._compute_jacobian

    def recording_jacobian(l, prev_mem, prev_spk, prev_h_prime):
        if l == 0:
            seen.append(prev_h_prime.detach())
        return real_jacobian(l, prev_mem, prev_spk, prev_h_prime)

    trainer._compute_jacobian = recording_jacobian
    _run(trainer)
    return seen[1], steps[0], trainer  # call at t=1 carries h' of t=0


def _h_prime(trainer, v):
    return 1.0 - torch.tanh(v - trainer.layer_threshold[0]).pow(2)


def test_surrogate_at_pre_reset_membrane():
    etlp_v, step, etlp = _etlp_membrane("r_snn")
    ostl_h, ostl_step, ostl = _ostl_h_prime("r_snn")
    spiking = step["spk"] > 0
    etlp_fc_v, fc_step, _ = _etlp_membrane("fc_snn")
    ostl_fc_h, ostl_fc_step, ostl_fc = _ostl_h_prime("fc_snn")

    show(
        "pre-reset surrogate",
        f"make test-pre-reset-surrogate\nr_snn in {N_IN}, hidden [{N_HID}], T={T}, strong input; step 0 of ETLP and OSTL",
        {"numbers": [f"spiking hidden neurons at t=0: {int(spiking.sum())} of {spiking.numel()}"]},
        {
            "the hidden layer spikes (the check is not vacuous)": bool(spiking.any()),
            "ETLP psi is taken at pre_reset_mem": torch.equal(etlp_v, step["pre"]),
            "ETLP: pre_reset_mem differs from mem_rec for spiking neurons": bool(
                (step["pre"][spiking] != step["mem"][spiking]).all()
            ),
            "OSTL h' is taken at pre_reset_mem": torch.allclose(ostl_h, _h_prime(ostl, ostl_step["pre"]), atol=1e-7),
            "OSTL h' differs from the one at mem_rec for spiking neurons": bool(
                (ostl_h[ostl_step["spk"] > 0] != _h_prime(ostl, ostl_step["mem"])[ostl_step["spk"] > 0]).all()
            ),
            "fc_snn: ETLP still uses mem_rec": torch.equal(etlp_fc_v, fc_step["mem"]),
            "fc_snn: OSTL still uses mem_rec": torch.allclose(ostl_fc_h, _h_prime(ostl_fc, ostl_fc_step["mem"]), atol=1e-7),
        },
    )
