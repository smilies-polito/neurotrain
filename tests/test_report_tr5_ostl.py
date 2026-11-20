"""Report for TR5: OSTL's hidden-layer update matches autograd for the reset the network really uses. CPU only, seconds.

Run with ``make test-tr5-ostl``.

Seam: ``OSTLTrainer.train_sample`` on a tiny ``fc_snn`` (one hidden layer + integrator head), the weight update it emits
read through ``_apply_update``. Reference: autograd through the hidden membrane (reset detached, as snnTorch does), with the
same spatial-only learning signal OSTL uses, so the two must agree.
"""

import torch
import torch.nn.functional as F

from show import seed, show

T, B, C, N_IN, N_HID = 8, 4, 3, 10, 8


def _cosine(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def _ostl_vs_autograd(reset_mechanism):
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    seed(0)
    net = NETWORK_REGISTRY["fc_snn"](
        in_shape=(N_IN,), num_classes=C, hidden_sizes=[N_HID], reset_mechanism=reset_mechanism
    )
    x = torch.rand(T, B, N_IN) * 2.0
    y = torch.randint(0, C, (B,))
    y_oh = F.one_hot(y, C).float()
    w_in, w_out = net.synapses[0].weight, net.synapses[1].weight
    threshold = net.neurons[0].threshold

    # Reference: autograd through the hidden membrane; weight on each step = L^t * h'^t (both from the same forward).
    net.reset()
    surrogate_loss = 0.0
    for t in range(T):
        spk_rec, mem_rec = net(x[t])
        signal = (mem_rec[-1].detach() - y_oh) @ w_out.detach()  # spatial-only learning signal
        h_prime = 1.0 - torch.tanh(mem_rec[0].detach() - threshold).pow(2)
        surrogate_loss = surrogate_loss + (signal * h_prime * mem_rec[0]).sum() / B
    reference = torch.autograd.grad(surrogate_loss, w_in)[0]

    trainer = TRAINER_REGISTRY["ostl"](
        network=net, lr=1e-2, batch_size=B, update_schedule="batch", use_optimizer=False
    )
    emitted = {}
    trainer._apply_update = lambda layer, g, rec_w, g_r: emitted.setdefault(id(layer), g.clone())
    trainer.train_sample(x, y)
    return _cosine(emitted[id(net.synapses[0])], reference)


def test_ostl_update_matches_autograd_for_each_reset():
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    cos_subtract = _ostl_vs_autograd("subtract")
    cos_zero = _ostl_vs_autograd("zero")

    rnet = NETWORK_REGISTRY["r_snn"](in_shape=(N_IN,), num_classes=C, hidden_sizes=[N_HID], reset_mechanism="subtract")
    rlif = rnet.layers[1]
    before = rlif.reset_mechanism
    TRAINER_REGISTRY["ostl"](network=rnet, lr=1e-2, batch_size=B, use_optimizer=False)
    after = rlif.reset_mechanism

    show(
        "OSTL hidden update vs autograd",
        f"make test-tr5-ostl\nfc_snn in {N_IN}, hidden [{N_HID}], T={T}, batch {B}, update_schedule batch",
        {
            "numbers": [
                f"cosine, subtract reset: {cos_subtract:.4f}",
                f"cosine, zero reset: {cos_zero:.4f}",
                f"RLeaky reset_mechanism before/after building the trainer: {before!r} / {after!r}",
            ]
        },
        {
            "subtract reset: cosine with autograd >= 0.99": cos_subtract >= 0.99,
            "zero reset: cosine with autograd >= 0.99": cos_zero >= 0.99,
            "RLeaky keeps its reset_mechanism": before == after,
        },
    )
