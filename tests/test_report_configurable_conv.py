"""Report for the configurable Conv network (D11): the stack comes from the config, the old
12C5-32C5 stays the default, and a medium preset exists for the table. CPU only, synthetic
CIFAR-sized input.

Run with ``make test-configurable-conv``.

Seam: ``NETWORK_REGISTRY["conv_snn"]`` built from config keys (default, ``preset="medium"``), then
``logits()`` after T steps; one batch through BPTT, OTTT, TP and DECOLLE from ``TRAINER_REGISTRY``.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

from progress import track
from show import layer_table, seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, C = 2, 2, 10
SHAPE = (3, 32, 32)

# Written down by hand from the architectures (bias-free convs and Linear), not read from the code.
DEFAULT_CONVS = [(3, 12, 5), (12, 32, 5)]  # 12C5-MP2-32C5-MP2-FC, no padding: 800 flat features
DEFAULT_PARAMS = 3 * 12 * 25 + 12 * 32 * 25 + 800 * C  # 18_500
MEDIUM_CONVS = [(3, 64, 3), (64, 128, 3), (128, 256, 3), (256, 256, 3)]  # 64C3-128C3-MP-256C3-MP-256C3-MP-FC
MEDIUM_PARAMS = 3 * 64 * 9 + 64 * 128 * 9 + 128 * 256 * 9 + 256 * 256 * 9 + 4096 * C  # 1_001_152


def _build(**kw):
    from networks import NETWORK_REGISTRY

    # low threshold so spikes (and gradients) reach every layer of the random-weight stack
    return NETWORK_REGISTRY["conv_snn"](in_shape=SHAPE, num_classes=C, threshold=0.1, **kw)


def _convs(net):
    return [(m.in_channels, m.out_channels, m.kernel_size[0]) for m in net.modules() if isinstance(m, nn.Conv2d)]


def _pools(net):
    return [type(m).__name__ for m in net.modules() if isinstance(m, nn.MaxPool2d)]


def _params(net):
    return sum(p.numel() for p in net.parameters())


def _data(g):
    return (torch.rand(T, B, *SHAPE, generator=g) < 0.4).float(), torch.randint(0, C, (B,), generator=g)


def test_configurable_conv_report():
    """Default config keeps 12C5-32C5; the medium preset builds the listed stack and yields
    [batch, 10] logits; four trainers each run one batch on it.
    Why it matters: the table's CIFAR-10 cell needs a Conv big enough to reach 80%.
    """
    from trainers import TRAINER_REGISTRY

    seed(0)
    asked = (
        "make test-configurable-conv\npytest tests/test_report_configurable_conv.py -s\n"
        f"conv_snn on {SHAPE}, {C} classes; default config, then preset='medium'; T={T}, batch={B}, CPU"
    )
    g = torch.Generator().manual_seed(0)
    x, y = _data(g)

    default, medium = _build(), _build(preset="medium")
    for net in (default, medium):
        net.reset()
        for t in range(T):
            net(x[t])
    lg = medium.logits()

    through = [
        f"default  convs {_convs(default)}  pools {_pools(default)}",
        f"medium   convs {_convs(medium)}  pools {_pools(medium)}",
        layer_table(medium, x[0]),
    ]
    out = [f"medium logits shape {list(lg.shape)}", f"sample 0 logits  {[round(v, 3) for v in lg[0].tolist()]}"]
    numbers = [
        f"default parameters  {_params(default)} (expect {DEFAULT_PARAMS})",
        f"medium parameters   {_params(medium)} (expect {MEDIUM_PARAMS})",
    ]

    ran = {}
    for name in track(["bptt", "ottt", "tp", "decolle"], "trainers on medium Conv"):
        kw = dict(preset="medium", out_integrator=name in ("tp", "decolle"))
        net = _build(**kw)
        before = [p.detach().clone() for p in net.parameters()]
        tr = TRAINER_REGISTRY[name](network=net, lr=1e-3, batch_size=B, seed=7)
        tr.reset()
        try:
            tr.train_sample(x, y)
            err = None
        except Exception as e:  # noqa: BLE001 - shown in the report
            err = f"{type(e).__name__}: {e}"
        changed = any(not torch.equal(a, p) for a, p in zip(before, net.parameters()))
        ran[name] = err is None and changed
        numbers.append(f"{name:8s} one batch  {'weights changed' if ran[name] else 'FAILED ' + str(err or 'no weight changed')}")

    checks = {
        "default config -> same layers and parameter count as today's 12C5-32C5": (
            _convs(default) == DEFAULT_CONVS and _pools(default) == ["MaxPool2d"] * 2 and _params(default) == DEFAULT_PARAMS
        ),
        "medium preset -> 64C3-128C3-MP-256C3-MP-256C3-MP-FC": (
            _convs(medium) == MEDIUM_CONVS and _pools(medium) == ["MaxPool2d"] * 3 and _params(medium) == MEDIUM_PARAMS
        ),
        "medium preset, logits() -> [batch, 10]": tuple(lg.shape) == (B, C),
        "BPTT, OTTT, TP, DECOLLE, one synthetic batch on the medium preset -> runs": all(ran.values()),
    }
    show("configurable conv", asked, {"in": [f"[time, batch, C, H, W]  {list(x.shape)}"], "through": through, "out": out, "numbers": numbers}, checks)
