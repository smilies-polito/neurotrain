from __future__ import annotations

from typing import Sequence, Tuple

import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

from networks.base_snn import BaseSNN
is_recurrent = False

# Named stacks. Each entry is (channels, kernel_sizes, pool_sizes, paddings) per block; a pool size of 1 means no pooling.
PRESETS = {
    # snnTorch tutorial baseline, the default: 12C5-MP2-32C5-MP2-FC
    "small": dict(channels=[12, 32], kernel_sizes=[5, 5], pool_sizes=[2, 2], paddings=[0, 0]),
    # table preset: 64C3-128C3-MP-256C3-MP-256C3-MP-FC ("same" padding keeps 32x32 inputs alive through four blocks)
    "medium": dict(channels=[64, 128, 256, 256], kernel_sizes=[3, 3, 3, 3], pool_sizes=[1, 2, 2, 2], paddings=[1, 1, 1, 1]),
}


class ConvSNN(BaseSNN):
    """
    Configurable conv-SNN: a stack of ``Conv -> (MaxPool) -> LIF`` blocks, then FC -> integrator head.

    The stack comes from ``preset`` ("small" = 12C5-MP2-32C5-MP2, the default; "medium" =
    64C3-128C3-MP-256C3-MP-256C3-MP) or from the explicit per-block lists ``channels``,
    ``kernel_sizes``, ``pool_sizes`` (1 = no pooling) and ``paddings``, which override the preset.

    Layers stay visible to trainers as ``conv{i}`` / ``pool{i}`` (only when pooled) / ``lif{i}``
    (i from 1), ``fc``, ``lif_out``, and ``layers`` = [conv1, lif1, conv2, lif2, ..., fc, lif_out].

    Single-step forward on (B,C,H,W); persistent membrane state; call reset() externally.
    Returns: (spk_rec, mem_rec) where each is a list of tensors per spiking layer.
    """
    net_tags = frozenset({"convolutional", "baseline", "snntorch_tutorial"})

    def __init__(
        self,
        in_shape: Tuple[int, int, int] | None = None,
        num_classes: int = 10,
        beta: float = 0.95,
        threshold: float = 1.0,
        spike_grad=None,
        out_integrator: bool = False,
        out_beta: float = 1.0,
        preset: str = "small",
        channels: Sequence[int] | None = None,
        kernel_sizes: Sequence[int] | None = None,
        pool_sizes: Sequence[int] | None = None,
        paddings: Sequence[int] | None = None,
    ) -> None:
        super().__init__()

        if in_shape is None:
            in_shape = (3, 32, 32)

        if len(in_shape) != 3:
            raise ValueError("in_shape must be (C, H, W).")
        self.in_shape = tuple(int(v) for v in in_shape)
        self._n_classes = int(num_classes)
        self.beta = float(beta)  # hidden decay; OTTT's trace decay reads it
        self.out_integrator = bool(out_integrator)

        if preset not in PRESETS:
            raise ValueError(f"Unknown conv preset {preset!r}. Known presets: {', '.join(PRESETS)}.")
        stack = dict(PRESETS[preset])
        for key, given in (("channels", channels), ("kernel_sizes", kernel_sizes),
                           ("pool_sizes", pool_sizes), ("paddings", paddings)):
            if given is not None:
                stack[key] = [int(v) for v in given]
        n_blocks = len(stack["channels"])
        if n_blocks == 0 or any(len(v) != n_blocks for v in stack.values()):
            raise ValueError(f"channels, kernel_sizes, pool_sizes and paddings need one entry per block, got {stack}.")
        self.stack = stack

        if spike_grad is None:
            spike_grad = surrogate.fast_sigmoid(slope=25)

        # --- Feature extractor: conv{i} -> pool{i} (optional) -> lif{i} ---
        layers = []
        dummy = torch.zeros(1, *self.in_shape)
        c_in = self.in_shape[0]
        for i, (c_out, k, pool, pad) in enumerate(
            zip(stack["channels"], stack["kernel_sizes"], stack["pool_sizes"], stack["paddings"]), start=1
        ):
            conv = nn.Conv2d(c_in, c_out, kernel_size=k, stride=1, padding=pad, bias=False)
            lif = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad, init_hidden=True, output=True)
            setattr(self, f"conv{i}", conv)
            setattr(self, f"lif{i}", lif)
            with torch.no_grad():
                dummy = conv(dummy)
            if pool > 1:
                setattr(self, f"pool{i}", nn.MaxPool2d(kernel_size=pool, stride=pool))
                with torch.no_grad():
                    dummy = getattr(self, f"pool{i}")(dummy)
            if min(dummy.shape[-2:]) < 1:
                raise ValueError(f"Block {i} shrinks the {self.in_shape} input to nothing; use a smaller stack.")
            layers += [conv, lif]
            c_in = c_out
        self.n_blocks = n_blocks
        flat_features = int(dummy.flatten(1).shape[1])

        # --- Classifier: flat_features -> num_classes ---
        self.fc = nn.Linear(flat_features, self._n_classes, bias=False)
        if self.out_integrator:
            # Pure Leaky Integrator: never fires, no decay (matches TP Sec 3.1).
            # Use mem_rec[-1] at the final timestep for prediction during eval.
            self.lif_out = snn.Leaky(
                beta=float(out_beta), threshold=1e9, spike_grad=spike_grad,
                init_hidden=True, output=True,
            )
        else:
            self.lif_out = snn.Leaky(beta=beta, threshold=threshold, spike_grad=spike_grad, init_hidden=True, output=True)

        # Minimal registry list (synapses + neurons)
        self.layers = nn.ModuleList([*layers, self.fc, self.lif_out])

        # Print initialization summary
        print(f"\n{'='*60}")
        print(f"  ConvSNN")
        print(f"{'='*60}")
        print(f"  {'Input Shape':<25} {self.in_shape}")
        print(f"  {'Num Classes':<25} {self._n_classes}")
        print(f"  {'Preset':<25} {preset}")
        print(f"  {'Conv Filters':<25} {stack['channels']} k={stack['kernel_sizes']} pad={stack['paddings']}")
        print(f"  {'Pools':<25} {stack['pool_sizes']}")
        print(f"  {'Flat Features':<25} {flat_features}")
        print(f"  {'Beta':<25} {beta}")
        print(f"  {'Threshold':<25} {threshold}")
        print(f"  {'Out Integrator':<25} {self.out_integrator}")
        print(f"{'='*60}\n")

    def forward(self, x: torch.Tensor):
        if x.dim() != 4 or tuple(x.shape[1:]) != self.in_shape:
            raise ValueError(f"Expected input (B,{self.in_shape}), got {tuple(x.shape)}.")

        spk_rec = []
        mem_rec = []

        # Conv -> (Pool) -> LIF, per block
        spk = x
        for i in range(1, self.n_blocks + 1):
            cur = getattr(self, f"conv{i}")(spk)
            pool = getattr(self, f"pool{i}", None)
            if pool is not None:
                cur = pool(cur)
            spk, mem = getattr(self, f"lif{i}")(cur)
            spk_rec.append(spk)
            mem_rec.append(mem)

        # FC -> LIF(out)
        flat = spk.flatten(1)
        spk_out, mem_out = self.lif_out(self.fc(flat))
        spk_rec.append(spk_out)
        mem_rec.append(mem_out)

        return spk_rec, mem_rec

    @property
    def n_classes(self) -> int:
        return self._n_classes

    def reset(self) -> None:
        for i in range(1, self.n_blocks + 1):
            getattr(self, f"lif{i}").reset_mem()
        self.lif_out.reset_mem()