"""Single-step recurrent spiking network whose hidden neuron is a setting (neuron-types plan).

A copy of ``r_snn.RSNN`` with an explicit if/elif on ``neuron``; ``r_snn.py`` itself is untouched, so
the detailed table cannot change. ``neuron="lif"`` builds exactly what ``RSNN`` builds.
"""

from __future__ import annotations

from math import prod
from typing import Sequence, Tuple

import snntorch as snn
import torch
import torch.nn as nn

from networks.base_snn import BaseSNN
from networks._components import build_spike_grad
from networks.neurons import RALIF

NEURONS = ("lif", "ralif", "rsynaptic")


class RSNNSwap(BaseSNN):
    """Recurrent SNN with explicit recurrent dynamics, single-step; the hidden neuron is ``neuron``.

    ``lif``: snnTorch RLeaky. ``ralif``: RALIF (needs ``tau_a``, ``beta_a``). ``rsynaptic``: snnTorch
    RSynaptic (needs ``alpha``). A parameter given to a neuron that does not use it is an error.
    The output head stays a Leaky integrator for every neuron; only the hidden neurons swap.

    `forward` performs exactly one timestep on `(B, *in_shape)` input.
    State reset is external via `reset()`.
    Returns: (spk_rec, mem_rec) with one entry per spiking layer (hidden rec layers + output).
    After each step ``pre_reset_mem[i]`` holds hidden layer i's membrane before the reset (subtract
    reset only; None otherwise). E-prop's pseudo-derivative is taken there.

    Args:
        out_beta: Decay of the integrator head (default 1.0, a pure running sum). The output
            layer (lif_out) is always an integrator head with threshold=1e9, so it never fires;
            predict with ``logits()``.
    """
    net_tags = frozenset({"fully_connected", "recurrent", "baseline"})
    is_recurrent = True

    def __init__(
        self,
        in_shape: Tuple[int, ...] | None = None,
        num_classes: int = 10,
        hidden_sizes: Sequence[int] = (256,),
        beta: float = 0.9,
        threshold: float = 1.0,
        surrogate: str = "fast_sigmoid",
        reset_mechanism: str = "subtract",
        out_beta: float = 1.0,
        neuron: str = "lif",
        alpha: float | None = None,
        tau_a: float | None = None,
        beta_a: float | None = None,
    ) -> None:
        super().__init__()
        self._check_neuron_args(neuron, alpha, tau_a, beta_a, reset_mechanism)
        self.neuron = neuron

        if in_shape is None:
            in_shape = (784,)

        if hidden_sizes is None:
            hidden_sizes = (256,)

        self.in_shape = tuple(int(v) for v in in_shape)
        self._n_classes = int(num_classes)
        self.beta = float(beta)  # hidden decay; OTTT's trace decay reads it
        self.out_integrator = True  # internal marker read by the trainers; not a config key
        self.out_beta = float(out_beta)

        hidden_sizes = [int(v) for v in hidden_sizes]
        if not hidden_sizes:
            raise ValueError("RSNNSwap requires at least one recurrent hidden layer.")
        if any(v <= 0 for v in hidden_sizes):
            raise ValueError("All hidden layer sizes must be positive integers.")

        spike_grad = build_spike_grad(surrogate)

        input_size = int(prod(self.in_shape))
        self.input_size = input_size
        self.hidden_size = list(hidden_sizes)

        self.input_layers = nn.ModuleList()
        self.recurrent_layers = nn.ModuleList()

        prev_features = input_size
        for layer_features in hidden_sizes:
            self.input_layers.append(nn.Linear(prev_features, layer_features, bias=False))
            if neuron == "lif":
                rlif = snn.RLeaky(
                    beta=float(beta),
                    linear_features=int(layer_features),
                    threshold=float(threshold),
                    spike_grad=spike_grad,
                    all_to_all=True,
                    learn_recurrent=True,
                    reset_delay=False,
                    reset_mechanism=reset_mechanism,
                    init_hidden=True,
                    output=True,
                )
            elif neuron == "ralif":
                rlif = RALIF(float(beta), float(threshold), spike_grad, int(layer_features), tau_a, beta_a)
            elif neuron == "rsynaptic":
                # reset_delay=True: snnTorch 0.9.4's RSynaptic raises TypeError with reset_delay=False
                # (its reset block reads the unset arguments `spk` and `mem`). The delayed reset subtracts
                # the previous spike in this step, which is the same dynamics (Eq. 6).
                rlif = snn.RSynaptic(
                    alpha=float(alpha),
                    beta=float(beta),
                    linear_features=int(layer_features),
                    threshold=float(threshold),
                    spike_grad=spike_grad,
                    all_to_all=True,
                    learn_recurrent=True,
                    reset_delay=True,
                    reset_mechanism=reset_mechanism,
                    init_hidden=True,
                    output=True,
                )
            if neuron != "ralif":
                # snnTorch builds the recurrent Linear with a bias; drop it (NET3) so no neuron
                # fires at initialisation without input, like the input and output Linears.
                rlif.recurrent = nn.Linear(int(layer_features), int(layer_features), bias=False)
            self.recurrent_layers.append(rlif)
            prev_features = int(layer_features)

        # Output head: pure Leaky Integrator (decay out_beta, threshold=1e9 so it never fires).
        self.fc_out = nn.Linear(prev_features, self.n_classes, bias=False)
        self.lif_out = snn.Leaky(
            beta=float(out_beta),
            threshold=1e9,
            spike_grad=spike_grad,
            reset_mechanism=reset_mechanism,
            init_hidden=True,
            output=True,
        )

        # Minimal alternating list (Linear, RLeaky, ..., Linear, Leaky)
        self.layers = nn.ModuleList()
        for fc, rlif in zip(self.input_layers, self.recurrent_layers):
            self.layers.append(fc)
            self.layers.append(rlif)
        self.layers.append(self.fc_out)
        self.layers.append(self.lif_out)

        # Print initialization summary
        print(f"\n{'='*60}")
        print(f"  RSNNSwap")
        print(f"{'='*60}")
        print(f"  {'Input Shape':<25} {self.in_shape}")
        print(f"  {'Recurrent Hidden':<25} {hidden_sizes}")
        print(f"  {'Num Classes':<25} {self._n_classes}")
        print(f"  {'Neuron':<25} {neuron} (alpha={alpha}, tau_a={tau_a}, beta_a={beta_a})")
        print(f"  {'Beta':<25} {beta}")
        print(f"  {'Threshold':<25} {threshold}")
        print(f"  {'Reset Mechanism':<25} {reset_mechanism}")
        print(f"  {'Out Beta':<25} {out_beta}")
        print(f"{'='*60}\n")

    def forward(self, x: torch.Tensor):
        if x.dim() < 2 or prod(x.shape[1:]) != prod(self.in_shape):
            raise ValueError(f"Expected input (B,{self.in_shape}) [{prod(self.in_shape)} elements], got {tuple(x.shape)}.")

        spk = x.reshape(x.shape[0], -1)

        spk_rec = []
        mem_rec = []
        self.pre_reset_mem = []

        # Recurrent hidden stack
        for fc, rlif in zip(self.input_layers, self.recurrent_layers):
            cur = fc(spk)
            out = rlif(cur)  # (spk, mem), or (spk, syn, mem) for rsynaptic
            spk, mem = out[0], out[-1]
            spk_rec.append(spk)
            mem_rec.append(mem)
            # The membrane before this step's reset (the paper's v^t, Eq. 6).
            if self.neuron == "ralif":
                self.pre_reset_mem.append(rlif.pre_reset_mem)
            elif rlif.reset_mechanism_val != 0:  # not subtract
                self.pre_reset_mem.append(None)
            elif self.neuron == "rsynaptic":
                self.pre_reset_mem.append(mem)  # delayed reset: the returned membrane is v^t
            else:  # lif, reset_delay=False: add back what the step removed (spike minus the reset
                # already applied from the previous membrane)
                self.pre_reset_mem.append(mem + (spk.detach() - rlif.reset) * rlif.threshold)

        # Output layer
        cur_out = self.fc_out(spk)
        spk_out, mem_out = self.lif_out(cur_out)
        spk_rec.append(spk_out)
        mem_rec.append(mem_out)

        return spk_rec, mem_rec

    @property
    def n_classes(self) -> int:
        return self._n_classes

    def reset(self, device: torch.device | None = None) -> None:
        for rlif in self.recurrent_layers:
            rlif.reset_mem()
        self.lif_out.reset_mem()

    @staticmethod
    def _check_neuron_args(neuron, alpha, tau_a, beta_a, reset_mechanism) -> None:
        needs = {"lif": (), "ralif": ("tau_a", "beta_a"), "rsynaptic": ("alpha",)}
        if neuron not in needs:
            raise ValueError(f"Unknown neuron {neuron!r}; use one of {', '.join(NEURONS)}.")
        given = {"alpha": alpha, "tau_a": tau_a, "beta_a": beta_a}
        for name, value in given.items():
            if name in needs[neuron] and value is None:
                raise ValueError(f"neuron={neuron!r} needs {name}.")
            if name not in needs[neuron] and value is not None:
                raise ValueError(f"neuron={neuron!r} does not use {name}; got {name}={value}.")
        if neuron == "ralif" and reset_mechanism != "subtract":
            raise ValueError(f"neuron='ralif' resets by subtraction only; got reset_mechanism={reset_mechanism!r}.")
