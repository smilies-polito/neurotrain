"""Adaptive LIF neurons (ALIF, RALIF) for the neuron-swap networks.

Equations: Bellec et al. 2020 ("A solution to the learning dilemma for recurrent networks of
spiking neurons"), Eqs. 8-10 and Q33 of the rebuttal notes. With b_t the adaptation state before
this step's spike:

    A_t     = v_th + beta_a * b_t          adaptive threshold (Eq. 8)
    z_t     = H(v_t - A_t)                 spike, through ``spike_grad``
    v_t+1   = beta * v_t + I_t+1 - z_t * A_t   subtract reset by the threshold that fired
    b_t+1   = rho * b_t + z_t              adaptation state (Eq. 10), rho = exp(-1 / tau_a)

``tau_a`` is in time steps. With ``beta_a = 0`` the threshold stays v_th and the neuron gives
exactly the spikes and membrane of snnTorch's ``Leaky`` (``ALIF``) or ``RLeaky`` (``RALIF``)
as ``conv_snn`` and ``r_snn`` configure them (tests/test_report_alif.py).

Both classes subclass snnTorch's ``LIF``, not ``Leaky``/``RLeaky``: TP's hook check
``isinstance(m, (snn.Leaky,))`` must not accept them silently.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from snntorch._neurons.neurons import LIF


class ALIF(LIF):
    """Adaptive LIF, built like ``snn.Leaky(init_hidden=True, output=True)`` (reset delayed by one step).

    Returns ``(spk, mem)``. State: ``mem``, ``b``, ``adaptive_threshold`` (the A used at the last
    step), all reset by ``reset_mem()``.
    """

    def __init__(self, beta: float, threshold: float, spike_grad, tau_a: float, beta_a: float) -> None:
        super().__init__(beta, threshold, spike_grad, init_hidden=True, output=True, reset_mechanism="subtract")
        self.beta_a = float(beta_a)
        self.rho = math.exp(-1.0 / float(tau_a))
        self.register_buffer("mem", torch.zeros(0), False)
        self.register_buffer("b", torch.zeros(0), False)
        self.register_buffer("adaptive_threshold", torch.zeros(0), False)

    def reset_mem(self) -> None:
        self.mem = torch.zeros_like(self.mem)
        self.b = torch.zeros_like(self.b)
        self.adaptive_threshold = torch.full_like(self.adaptive_threshold, float(self.threshold))

    def forward(self, input_: torch.Tensor):
        if self.mem.shape != input_.shape:
            self.mem = torch.zeros_like(input_)
            self.b = torch.zeros_like(input_)
            self.adaptive_threshold = torch.full_like(input_, float(self.threshold))
        # Delayed reset, as Leaky: the previous spike, recomputed from the membrane and the
        # threshold that fired it, subtracted by that same threshold.
        reset = self.spike_grad(self.mem - self.adaptive_threshold).clone().detach()
        self.mem = self.beta.clamp(0, 1) * self.mem + input_ - reset * self.adaptive_threshold
        self.adaptive_threshold = self.threshold + self.beta_a * self.b
        spk = self.spike_grad(self.mem - self.adaptive_threshold)
        self.b = self.rho * self.b + spk
        return spk, self.mem


class RALIF(LIF):
    """Recurrent adaptive LIF, built like ``r_snn`` builds ``snn.RLeaky``: all-to-all learnable
    recurrent Linear without bias, ``reset_delay=False`` (the reset acts in the step that fires).

    Returns ``(spk, mem)``. After each step, ``adaptive_threshold`` is the A_t of this step and
    ``pre_reset_mem`` the membrane before this step's spike reset (E-prop takes its pseudo-derivative
    there). State: ``spk``, ``mem``, ``b``, all reset by ``reset_mem()``.
    """

    def __init__(self, beta: float, threshold: float, spike_grad, linear_features: int,
                 tau_a: float, beta_a: float) -> None:
        super().__init__(beta, threshold, spike_grad, init_hidden=True, output=True, reset_mechanism="subtract")
        self.beta_a = float(beta_a)
        self.rho = math.exp(-1.0 / float(tau_a))
        self.recurrent = nn.Linear(int(linear_features), int(linear_features), bias=False)
        self.register_buffer("spk", torch.zeros(0), False)
        self.register_buffer("mem", torch.zeros(0), False)
        self.register_buffer("b", torch.zeros(0), False)
        self.adaptive_threshold = None
        self.pre_reset_mem = None

    def reset_mem(self) -> None:
        self.spk = torch.zeros_like(self.spk)
        self.mem = torch.zeros_like(self.mem)
        self.b = torch.zeros_like(self.b)

    def forward(self, input_: torch.Tensor):
        if self.mem.shape != input_.shape:
            self.spk = torch.zeros_like(input_)
            self.mem = torch.zeros_like(input_)
            self.b = torch.zeros_like(input_)
        a_t = self.threshold + self.beta_a * self.b
        self.reset = self.spike_grad(self.mem - a_t).clone().detach()  # as RLeaky.mem_reset, at A_t
        base = self.beta.clamp(0, 1) * self.mem + input_ + self.recurrent(self.spk)
        self.mem = base - self.reset * a_t
        self.spk = self.spike_grad(self.mem - a_t)
        self.mem = self.mem - (self.spk - self.reset) * a_t  # avoid double reset, as RLeaky
        # Membrane before this step's reset, written as r_snn writes it so that beta_a = 0 gives its numbers.
        self.pre_reset_mem = self.mem + (self.spk.detach() - self.reset) * a_t
        self.b = self.rho * self.b + self.spk
        self.adaptive_threshold = a_t
        return self.spk, self.mem
