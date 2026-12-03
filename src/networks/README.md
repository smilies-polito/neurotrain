# Networks

Single-timestep spiking networks built from snnTorch layers. Each is registered by name in
`NETWORK_REGISTRY` (`src/networks/__init__.py`) and has a default YAML in `config/default/models/`.

| Key | Class | File | Architecture |
|---|---|---|---|
| `fc_snn` | `FCSNN` | `fc_snn.py` | `[Linear -> Leaky] x N -> Linear -> integrator head` |
| `r_snn` | `RSNN` | `r_snn.py` | `[Linear -> RLeaky (all-to-all recurrence)] x N -> Linear -> integrator head` |
| `conv_snn` | `ConvSNN` | `conv_snn.py` | `[Conv -> (MaxPool) -> Leaky] x N -> Flatten -> Linear -> integrator head` |
| `r_snn_swap` | `RSNNSwap` | `r_snn_swap.py` | `r_snn` with the hidden neuron as a setting |
| `conv_snn_swap` | `ConvSNNSwap` | `conv_snn_swap.py` | `conv_snn` with the hidden neuron as a setting |
| `vgg9` | `VGG9` (factory `vgg9`) | `vgg9.py` | 8 weight-standardized conv blocks + a configurable head |

## Shared behaviour

- `forward(x)` runs **one timestep**; the trainer owns the time loop.
- Neuron state persists across calls (`init_hidden=True`) until `reset()`; call it before each sample sequence.
- `forward` returns `(spk_rec, mem_rec)`: one tensor per spiking layer for that timestep, in layer order, the output layer last.
- The output layer is an **integrator head**: a Leaky neuron with threshold `1e9` that never fires, with decay `out_beta`
  (default `1.0`, a running sum of the output currents). `logits()` returns its membrane after the last step,
  `[batch, n_classes]`; evaluation and the trainers predict from it.
- `predictions(logits)` takes the argmax, and counts an exact tie for the maximum as wrong (`-1`), so a silent network is
  not rewarded for picking class 0.
- In the FC, RC and Conv networks no `Linear` or `Conv` layer has a bias (the recurrent `Linear` of `r_snn` included), so no
  neuron fires without input.
- Constructors are strict: an argument a network does not have is a `TypeError`, and the campaign builder refuses an unknown
  model key before any run.

## FC, RC and Conv parameters

Common to `fc_snn`, `r_snn`, `conv_snn` and their swap variants:

- `in_shape`: input shape without the batch dimension (FC / RC flatten it; Conv needs `(C, H, W)`).
- `num_classes`: output classes.
- `beta`, `threshold`: hidden-neuron decay and firing threshold.
- `surrogate`: `"fast_sigmoid"` (snnTorch, slope 25; default) or `"atan"`.
- `out_beta`: decay of the integrator head.

FC and RC also take `hidden_sizes` (one width per hidden layer; RC needs at least one) and `reset_mechanism`
(`"subtract"` default, or `"zero"`). After each step, RC networks expose `pre_reset_mem[i]`, the membrane of hidden layer
`i` before the reset (subtract reset only).

Conv builds its stack from `preset` or from explicit per-block lists, which override the preset:

- `preset`: `"small"` = 12C5-MP2-32C5-MP2, or `"medium"` = 64C3-128C3-MP2-256C3-MP2-256C3-MP2 (default of `conv_snn`;
  `conv_snn_swap` defaults to `"small"`).
- `channels`, `kernel_sizes`, `pool_sizes` (1 = no pooling), `paddings`: one entry per block.

Layers are reachable by name: `conv{i}`, `pool{i}` (pooled blocks only), `lif{i}`, `fc`, `lif_out`, plus `layers`.

```python
from networks import NETWORK_REGISTRY

net = NETWORK_REGISTRY["conv_snn"](in_shape=(2, 32, 32), num_classes=11, preset="small")
net.reset()
for x_t in frames:            # frames: [T, B, 2, 32, 32]
    spk_rec, mem_rec = net(x_t)
pred = net.predictions(net.logits())
```

## Swappable neurons

`r_snn_swap` and `conv_snn_swap` build exactly `r_snn` / `conv_snn` with `neuron: lif`, and take the hidden neuron as a
setting (the head stays the integrator):

| Network | `neuron` | Extra parameters |
|---|---|---|
| `r_snn_swap` | `lif` (snnTorch RLeaky), `ralif` (adaptive LIF), `rsynaptic` (snnTorch RSynaptic) | `ralif`: `tau_a`, `beta_a`; `rsynaptic`: `alpha` |
| `conv_snn_swap` | `lif`, `alif` (adaptive LIF), `synaptic`, `alpha` (snnTorch) | `alif`: `tau_a`, `beta_a`; `synaptic` / `alpha`: `alpha` |

A parameter given to a neuron that does not use it is an error. The adaptive neurons (`ALIF`, `RALIF`) are in
`neurons.py` (Bellec et al. 2020, Eqs. 8-10; `tau_a` in time steps); with `beta_a = 0` they reproduce `Leaky` / `RLeaky`
exactly. Each trainer declares the neurons it supports in `NEURONS`; any other pairing is refused before training.

## VGG9

`vgg9(in_channels, num_classes, input_shape, head_type, ...)` builds a spiking VGG-9: 8 weight-standardized conv blocks
(`channels`, default 64-128-256-256-512-512-512-512) with a fixed gain `conv_gain`, LIF neurons, and one of two heads:

- `head_type: "leaky_integrator"` (TP-style): needs `use_tp_pool: true` (MaxPool after blocks 2, 4, 6, AdaptiveAvgPool to
  `li_head_spatial` after block 8), and a leaky-integrator readout with leak `li_head_leak`.
- `head_type: "global_linear"` (OTTT-style): AvgPool 2x2 after the blocks in `pool_after_blocks` (default 2 and 4), then
  global average pooling and a Linear layer.

Other parameters: `scale_after_lif` (post-LIF scaling, 0 = off), `beta`, `threshold`, `reset_mechanism`, `surrogate_kind`
(`"atan"` or `"sigmoid"`), `surrogate_scale`, `surrogate_slope`. The per-trainer recipes (TP, OTTT) are sections of
`config/default/models/vgg9.yaml`.

## Adding a network

Subclass `BaseSNN`, implement `forward`, `reset` and `n_classes`, register the class in `NETWORK_REGISTRY`, and add
`config/default/models/<name>.yaml` with its `net_type`. Then check it with
`python3 src/campaign/contract_check.py --model <name>`. See
[`docs/HOW_TO_RUN_CUSTOM_EXPERIMENTS.md`](../../docs/HOW_TO_RUN_CUSTOM_EXPERIMENTS.md) for the full walkthrough.
