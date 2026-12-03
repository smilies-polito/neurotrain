"""Report: DECOLLE's Conv local readouts keep the spatial map (no global average pooling)
and the local gradient goes through the pooling layers. CPU only, synthetic input, a few seconds.

Run with ``make test-decolle-conv-readouts``.

Seam: ``TRAINER_REGISTRY["decolle"]`` on ``NETWORK_REGISTRY["conv_snn"]`` (tiny stack, then the medium
preset). The readout size is read from the trainer's local readout matrices; the gradient is the
``.grad`` the trainer hands to its optimizer after one time step, compared with autograd on the same
local loss written independently in the test.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from progress import track
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

B, C, THR, SCALE = 4, 3, 0.1, 5.0
TINY_SHAPE = (1, 12, 12)
TINY = dict(channels=[3, 4], kernel_sizes=[3, 3], pool_sizes=[2, 2], paddings=[1, 1])
# Written by hand: tiny = 3C3-MP2-4C3-MP2 on 12x12 -> 3x6x6 and 4x3x3 pooled maps.
TINY_READOUT = [3 * 6 * 6, 4 * 3 * 3]
# medium = 64C3-128C3-MP-256C3-MP-256C3-MP on 32x32 -> 64x32x32, 128x16x16, 256x8x8, 256x4x4.
MEDIUM_READOUT = [64 * 32 * 32, 128 * 16 * 16, 256 * 8 * 8, 256 * 4 * 4]


def _net(shape, **kw):
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY["conv_snn"](in_shape=shape, num_classes=C, threshold=THR, **kw)


def _trainer(net):
    from trainers import TRAINER_REGISTRY

    return TRAINER_REGISTRY["decolle"](
        network=net, lr=0.0, batch_size=B, seed=0, surrogate="sigmoid", surrogate_scale=SCALE
    )


def _readout_sizes(tr):
    return [int(g.shape[1]) for g in tr.G[:-1]]  # the last layer is the head (identity readout)


def _local_grads(tr, x, y):
    """Conv weight grads the trainer gives its optimizer after one step (T = 1)."""
    seen = []
    real = tr._optimizer_step

    def spy():
        seen.extend(p.grad.clone() for g in tr.optimizer.param_groups[:2] for p in g["params"])
        real()

    tr._optimizer_step = spy
    tr.reset()
    tr.train_sample(x, y)
    return seen


def _autograd_grads(net, tr, x, y):
    """Independent autograd of each layer's local loss 0.5*mean((G s - onehot)^2), spikes by a hard
    threshold with the trainer's sigmoid surrogate derivative, layer input treated as given."""
    tgt = F.one_hot(y, C).float()
    a, out = x[0], []
    for i in (1, 2):
        w = getattr(net, f"conv{i}").weight.detach().clone().requires_grad_(True)
        pool = getattr(net, f"pool{i}")
        u = pool(F.conv2d(a, w, padding=1)) - THR
        sig = torch.sigmoid(SCALE * u)
        spk = (u > 0).float().detach() + sig - sig.detach()
        loss = 0.5 * ((spk.flatten(1) @ tr.G[i - 1].t() - tgt) ** 2).mean()
        out.append(torch.autograd.grad(loss, w)[0])
        a = (u > 0).float().detach()
    return out


def test_decolle_conv_readouts_report():
    """Readout input is the whole pooled map (tiny and medium); the local gradient through pooling
    equals autograd's. Why it matters: with a pooled readout and an unpooled update DECOLLE's conv
    layers learn from a gradient that is not the gradient of anything."""
    seed(0)
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(1, B, *TINY_SHAPE, generator=g) < 0.5).float()
    y = torch.tensor([0, 1, 2, 1])

    tiny = _net(TINY_SHAPE, **TINY)
    tr = _trainer(tiny)
    sizes = _readout_sizes(tr)
    medium_sizes = _readout_sizes(_trainer(_net((3, 32, 32), preset="medium")))

    grads = _local_grads(tr, x, y)
    ref = _autograd_grads(tiny, tr, x, y)
    cos = [
        float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)) for a, b in zip(grads, ref)
    ]
    close = all(torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(grads, ref))

    show(
        "DECOLLE Conv readouts",
        "make test-decolle-conv-readouts\ntiny conv_snn 3C3-MP2-4C3-MP2 on 1x12x12, then the medium preset; "
        f"decolle, {C} classes, batch {B}, T=1, CPU",
        {
            "in": [f"input [time, batch, C, H, W] {list(x.shape)}, labels {y.tolist()}"],
            "through": [
                f"tiny readout input per Conv layer  {sizes}  (hand-computed {TINY_READOUT})",
                f"medium readout input per Conv layer  {medium_sizes}  (hand-computed {MEDIUM_READOUT})",
            ],
            "out": [f"conv{i + 1} weight grad vs autograd, cosine  {c:.6f}" for i, c in enumerate(cos)],
            "numbers": [f"max |trainer - autograd|  {max(float((a - b).abs().max()) for a, b in zip(grads, ref)):.2e}"],
        },
        {
            "local readout input size per Conv layer → the full pooled feature map, not channels only": (
                sizes == TINY_READOUT and medium_sizes == MEDIUM_READOUT
            ),
            "local gradient through a pooling layer vs autograd → match": close and min(cos) > 0.9999,
        },
    )
    assert sizes == TINY_READOUT and medium_sizes == MEDIUM_READOUT and close
