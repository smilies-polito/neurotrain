"""Report for TESS: the layer-local learning rule trains a network on a fixed batch, and refuses what it cannot do.
CPU only, seconds.

Run with ``make test-tess``.

Seam: ``TRAINER_REGISTRY["tess"]`` on tiny networks, one fixed batch of class-dependent Bernoulli spikes
(B=16, T=8), 30 calls of ``train_sample``. ``last_local_losses`` holds the mean local cross-entropy of every
hidden layer, then of the output head, over the time steps of the last call.
"""

import pytest
import snntorch as snn
import torch

from show import seed, show

T, B, C, CALLS, LR = 8, 16, 4, 30, 1e-2


def _trainer(network, **kw):
    from trainers import TRAINER_REGISTRY

    return TRAINER_REGISTRY["tess"](network=network, lr=kw.pop("lr", LR), batch_size=B, **kw)


def _fc(hidden_sizes=(32, 32)):
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY["fc_snn"](in_shape=[20], hidden_sizes=list(hidden_sizes), num_classes=C)


def _fixed_batch(n_inputs: int):
    """[T, B, n_inputs] Bernoulli spikes: class c fires its own block of inputs at rate 0.8, the rest at 0.1."""
    torch.manual_seed(0)
    target = torch.arange(B) % C
    rate = torch.full((B, n_inputs), 0.1)
    block = n_inputs // C
    for i, c in enumerate(target.tolist()):
        rate[i, c * block:(c + 1) * block] = 0.8
    return (torch.rand(T, B, n_inputs) < rate).float(), target


def _train(trainer, data, target):
    first = None
    for _ in range(CALLS):
        trainer.train_sample(data, target)
        first = first or list(trainer.last_local_losses)
    return first, list(trainer.last_local_losses)


def test_square_wave_projection():
    """B for C=4, D=32 is a (4, 32) square wave in {-1/32, 0, +1/32}, identical across two builds."""
    seed(0)
    b1, b2 = _trainer(_fc((32, 32))).B0, _trainer(_fc((32, 32))).B0
    rows = [f"B[0] shape {list(b1.shape)}, distinct values {sorted(set(b1.flatten().tolist()))}"]
    allowed = {-1 / 32, 0.0, 1 / 32}
    checks = {
        "B has shape (classes, layer width) = (4, 32)": tuple(b1.shape) == (C, 32),
        "every entry of B is -1/32, 0 or +1/32": set(b1.flatten().tolist()) <= allowed,
        "two trainer builds give the identical B": torch.equal(b1, b2),
    }
    show("tess projection", "make test-tess\npytest tests/test_report_tess.py -s\nB of the first hidden layer, C=4, D=32",
         {"out": rows}, checks)


def test_fc_local_losses_drop():
    """On one fixed batch every layer's local loss is lower after 30 updates than after the first."""
    seed(0)
    data, target = _fixed_batch(20)
    trainer = _trainer(_fc())
    first, last = _train(trainer, data, target)
    names = ["hidden 1", "hidden 2", "head"]
    rows = [f"{n:9s} first {a:.4f}  last {b:.4f}" for n, a, b in zip(names, first, last)]
    checks = {f"{n}: local loss goes down ({a:.3f} -> {b:.3f})": b < a for n, a, b in zip(names, first, last)}
    checks["update_count == 30"] = trainer.update_count == CALLS
    show("tess fc", "make test-tess\npytest tests/test_report_tess.py -s\nfc_snn 20-32-32-4, B=16, T=8, lr 1e-2, 30 calls",
         {"numbers": rows}, checks)


def test_refusals():
    """What TESS cannot do raises ValueError: step schedule, recurrent net, non-Leaky neuron, burn_in >= T."""
    from networks import NETWORK_REGISTRY

    seed(0)
    data, target = _fixed_batch(20)

    def message(build):
        with pytest.raises(ValueError) as info:
            build()
        return str(info.value)

    synaptic = _fc()
    synaptic.neurons[0] = snn.Synaptic(alpha=0.9, beta=0.9, init_hidden=True, output=True)
    recurrent = NETWORK_REGISTRY["r_snn"](in_shape=[20], hidden_sizes=[8], num_classes=C)
    msgs = {
        "update_schedule=step": message(lambda: _trainer(_fc(), update_schedule="step")),
        "r_snn": message(lambda: _trainer(recurrent)),
        "Synaptic neuron": message(lambda: _trainer(synaptic)),
        "burn_in=8, T=8": message(lambda: _trainer(_fc(), burn_in=T).train_sample(data, target)),
    }
    checks = {
        "update_schedule=step -> ValueError": "step" in msgs["update_schedule=step"],
        "recurrent net -> ValueError saying feed-forward": "feed-forward" in msgs["r_snn"],
        "Synaptic neuron -> ValueError naming Synaptic": "Synaptic" in msgs["Synaptic neuron"],
        "burn_in >= T -> ValueError": "burn_in" in msgs["burn_in=8, T=8"],
    }
    show("tess refusals", "make test-tess\npytest tests/test_report_tess.py -s\nfour cases TESS must refuse",
         {"out": [f"{k}: {v[:90]}" for k, v in msgs.items()]}, checks)


def test_nonfinite_guard():
    """A NaN weight makes train_sample raise FloatingPointError instead of stepping."""
    seed(0)
    data, target = _fixed_batch(20)
    net = _fc()
    with torch.no_grad():
        net.synapses[0].weight[0, 0] = float("nan")
    trainer = _trainer(net)
    with pytest.raises(FloatingPointError) as info:
        trainer.train_sample(data, target)
    show("tess guard", "make test-tess\npytest tests/test_report_tess.py -s\none hidden weight set to NaN",
         {"out": [str(info.value)]},
         {"NaN weight -> FloatingPointError, no optimizer step": trainer.update_count == 0})


def _conv():
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY["conv_snn"](in_shape=(1, 16, 16), preset="small", num_classes=C)


def _vgg9(head_type: str):
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY["vgg9"](
        in_channels=1, num_classes=C, input_shape=(1, 16, 16), head_type=head_type,
        channels=[8, 8, 8, 8, 8, 8, 8, 8], use_tp_pool=True,
        conv_gain=3.0,  # at gain 1 the deep blocks of such a thin net never fire, and there is nothing to learn from
    )


def _image_batch():
    data, target = _fixed_batch(16 * 16)
    return data.reshape(T, B, 1, 16, 16), target


def _report_drop(title: str, trainer, names):
    data, target = _image_batch()
    first, last = _train(trainer, data, target)
    rows = [f"{n:9s} first {a:.4f}  last {b:.4f}" for n, a, b in zip(names, first, last)]
    checks = {f"{n}: local loss goes down ({a:.3f} -> {b:.3f})": b < a for n, a, b in zip(names, first, last)}
    show(title, f"make test-tess\npytest tests/test_report_tess.py -s\n{title}, B=16, T=8, lr 1e-2, 30 calls",
         {"numbers": rows}, checks)


def test_conv_local_losses_drop():
    """On the small Conv network every local loss is lower after 30 updates than after the first."""
    seed(0)
    _report_drop("tess conv_snn small", _trainer(_conv()), ["conv 1", "conv 2", "head"])


@pytest.mark.parametrize("head_type", ["leaky_integrator", "global_linear"])
def test_vgg9_local_losses_drop(head_type):
    """On a tiny VGG9 (8 channels per block) every local loss drops, with either output head."""
    seed(0)
    _report_drop(f"tess vgg9 {head_type}", _trainer(_vgg9(head_type)), [f"conv {i}" for i in range(1, 9)] + ["head"])


def test_conv_update_shapes():
    """After one call every conv weight and the head weight has changed (so each got a finite, non-zero update)."""
    seed(0)
    data, target = _image_batch()
    net = _conv()
    names = ["conv1.weight", "conv2.weight", "fc.weight"]
    before = {n: p.detach().clone() for n, p in net.named_parameters() if n in names}
    _trainer(net).train_sample(data, target)
    after = dict(net.named_parameters())
    rows = [f"{n}: max |change| {(after[n] - before[n]).abs().max():.2e}" for n in names]
    checks = {f"{n} changed and finite": bool(torch.isfinite(after[n]).all()) and not torch.equal(after[n], before[n])
              for n in names}
    show("tess conv update", "make test-tess\npytest tests/test_report_tess.py -s\none train_sample on conv_snn small",
         {"numbers": rows}, checks)
