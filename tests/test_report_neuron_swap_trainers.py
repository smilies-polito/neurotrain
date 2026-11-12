"""Report for the trainers on the swap networks (neuron-types plan, phase 3). CPU only, a few seconds.

Run with ``make test-neuron-swap-trainers``.

Seam: ``TRAINER_REGISTRY[...]`` built on ``r_snn_swap`` / ``conv_snn_swap`` tiny networks, ``train_sample``
on random binary data. BPTT and OTTT run on every pair, E-prop on the RC pairs, DECOLLE on the Conv pairs;
TP must refuse every non-LIF neuron at construction.
"""

import torch

from progress import track
from show import seed, show

T, B, C = 10, 4, 4
RC = dict(in_shape=(20,), num_classes=C, hidden_sizes=[8])
CONV = dict(in_shape=(2, 16, 16), num_classes=C, preset="small")
NEURONS = {
    "r_snn_swap": (RC, {"ralif": dict(tau_a=20.0, beta_a=0.07), "rsynaptic": dict(alpha=0.9)}),
    "conv_snn_swap": (CONV, {
        "alif": dict(tau_a=10.0, beta_a=0.07), "synaptic": dict(alpha=0.9), "alpha": dict(alpha=0.95, beta=0.85)}),
}
TRAINERS = {  # trainer -> the networks it runs on
    "bptt": ("r_snn_swap", "conv_snn_swap"),
    "ottt": ("r_snn_swap", "conv_snn_swap"),
    "eprop": ("r_snn_swap",),
    "decolle": ("conv_snn_swap",),
}


def _network(net_name, neuron):
    from networks import NETWORK_REGISTRY

    args, neurons = NEURONS[net_name]
    return NETWORK_REGISTRY[net_name](**args, neuron=neuron, **neurons[neuron])


def _two_steps(trainer_name, net_name, neuron):
    """Build the pair, run train_sample twice; return (losses, number of weight tensors that changed)."""
    from trainers import TRAINER_REGISTRY

    net = _network(net_name, neuron)
    with torch.no_grad():  # a tiny random network is silent for Alpha; scale so spikes (and gradients) exist
        for p in net.parameters():
            p.mul_(3.0)
    trainer = TRAINER_REGISTRY[trainer_name](network=net, lr=1e-2, batch_size=B)
    before = [p.detach().clone() for p in net.parameters()]
    losses = []
    for _ in range(2):  # the second step would raise "backward through the graph a second time" if state leaked
        data = (torch.rand(T, B, *net.in_shape) < 0.4).float()
        loss, _ = trainer.train_sample(data, torch.randint(0, C, (B,)))
        losses.append(float(loss))
    changed = sum(not torch.equal(b, p.detach()) for b, p in zip(before, net.parameters()))
    return losses, changed


def test_trainers_run_on_new_neurons():
    seed(0)
    rows, checks = [], {}
    pairs = [(t, n, neuron) for t, nets in TRAINERS.items() for n in nets for neuron in NEURONS[n][1]]
    for trainer, net_name, neuron in track(pairs, label="trainer x neuron", total=len(pairs)):
        losses, changed = _two_steps(trainer, net_name, neuron)
        label = f"{trainer} on {net_name}/{neuron}"
        rows.append(f"{label}: losses {losses[0]:.3f} {losses[1]:.3f}, weight tensors changed {changed}")
        checks[f"{label}: two train_sample calls, finite loss, a weight changed"] = (
            all(torch.isfinite(torch.tensor(losses))) and changed > 0)
    show("trainers on new neurons", f"make test-neuron-swap-trainers\ntiny swap networks (weights x3), batch {B}, T = {T}, random binary data",
         {"numbers": rows}, checks)


def test_tp_refuses_non_lif():
    from trainers import TRAINER_REGISTRY

    rows, checks = [], {}
    for net_name, (_, neurons) in NEURONS.items():
        for neuron in neurons:
            net = _network(net_name, neuron)
            try:
                TRAINER_REGISTRY["tp"](network=net, lr=1e-3, batch_size=B)
                message = None
            except ValueError as e:
                message = str(e)
            rows.append(f"{net_name}/{neuron}: {message}")
            # the class of the hidden neuron, as the message must name it
            hidden = type(net.recurrent_layers[0] if net_name == "r_snn_swap" else net.lif1).__name__
            checks[f"tp on {net_name}/{neuron} -> ValueError naming {hidden}"] = message is not None and hidden in message
    show("TP refuses non-LIF", "make test-neuron-swap-trainers\nTPTrainer built on every non-LIF swap network",
         {"numbers": rows}, checks)
