"""Report for NET3: the RC recurrent Linear has no bias, so no hidden neuron fires without input.
CPU only, a few seconds.

Run with ``make test-recurrent-bias``.

Seam: ``NETWORK_REGISTRY["r_snn"]`` (tiny RC), built fresh and run for T steps on a zero input.
"""

import torch

from progress import track
from show import layer_table, seed, show

T = 20
BATCH = 4
IN, HIDDEN, CLASSES = 20, [64, 32], 4


def _fresh_net():
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY["r_snn"](in_shape=(IN,), num_classes=CLASSES, hidden_sizes=HIDDEN)


def _hidden_spikes_per_layer(net) -> list[int]:
    """Total hidden spikes over T steps with zero input, one entry per hidden layer."""
    net.reset()
    x = torch.zeros(BATCH, IN)
    totals = [0] * len(HIDDEN)
    with torch.no_grad():
        for _ in range(T):
            spk_rec, _ = net(x)
            for i in range(len(HIDDEN)):
                totals[i] += int(spk_rec[i].sum().item())
    return totals


def test_recurrent_linear_has_no_bias():
    net = _fresh_net()
    assert all(rlif.recurrent.bias is None for rlif in net.recurrent_layers)


def test_fresh_network_is_silent_on_zero_input():
    for s in range(5):
        torch.manual_seed(s)
        assert sum(_hidden_spikes_per_layer(_fresh_net())) == 0


def test_report_recurrent_bias():
    seed(0)
    net = _fresh_net()
    biases = [rlif.recurrent.bias for rlif in net.recurrent_layers]
    totals = _hidden_spikes_per_layer(net)

    # Fresh networks over several seeds: the bug fired 15-43% of neurons in a given draw.
    per_seed = []
    for s in track(range(5), label="fresh networks", total=5):
        torch.manual_seed(s)
        per_seed.append(sum(_hidden_spikes_per_layer(_fresh_net())))

    show(
        "recurrent bias",
        f"make test-recurrent-bias\ntiny RC r_snn, in {IN}, hidden {HIDDEN}, {CLASSES} classes, "
        f"zero input [{BATCH}, {IN}], T={T}, CPU",
        {
            "in": [
                f"input  [batch, features] = [{BATCH}, {IN}]  all zeros",
                f"steps  {T}",
            ],
            "through": [
                *[
                    f"hidden {i}  recurrent Linear bias  {b}"
                    for i, b in enumerate(biases)
                ],
                layer_table(net, torch.zeros(BATCH, IN)),
            ],
            "out": [f"hidden {i}  spikes over T  {n}" for i, n in enumerate(totals)],
            "numbers": [f"spikes over T, fresh networks, seeds 0-4  {per_seed}"],
        },
        {
            "recurrent Linear bias → None": all(b is None for b in biases),
            "hidden spikes over T with zero input, fresh network → 0": sum(totals) == 0
            and sum(per_seed) == 0,
        },
    )
