"""
E-prop on feed-forward fully connected SNNs (``FCSNN``), a bounded extension of ``EpropTrainer``.

    G. Bellec et al., "A solution to the learning dilemma for recurrent networks of spiking
    neurons," Nature Communications, vol. 11, no. 3625, 2020. DOI: 10.1038/s41467-020-17236-y

Boundary: the paper defines E-prop for one recurrent layer (Eqs. 4, 6-7, 22-23, 28-29), and
``EpropTrainer`` refuses anything else. This trainer applies the same rule to a stack of
feed-forward hidden layers with the integrator readout of ``FCSNN``.
  - One hidden layer: exactly the original E-prop with no recurrent weights (a software integration).
  - Several hidden layers: the first layers need a learning signal the paper does not define
    (the adaptation, see ``feedback``).

Equation map (paper -> code), for hidden layer l with input x^{l-1} (x^0 = the input at step t):
──────────────────────────────────────────────────────────────────────
  Eq. 6-7    LIF membrane and spike            mem_rec[l] (pre-reset v^t), spk_rec[l]
  Eq. 22     eps_ji = F_alpha(x_i)             x_bar[l]
  Eq. 23     e_ji = psi_j * eps_ji             e (inside trace)
  Eq. 28     F_kappa(e)                        trace[l]
  Eq. 29     err = softmax(y) - onehot         err
  Eq. 4      learning signal L_j = sum_k B_jk err_k    _learning_signals
  Methods    pseudo-derivative psi             _psi
──────────────────────────────────────────────────────────────────────
Weight update: dW^l_ji = sum_t L^l_j(t) * F_kappa(e^l_ji)(t); output weights
dW_out = sum_t err(t)^T F_kappa(z^last)(t).

``feedback`` (the learning signal of each hidden layer):
  symmetric_last  last hidden layer L = err @ W_out (symmetric, Eq. 4); every earlier layer
                  L = err @ B_l^T with a fixed random B_l (the paper's "random e-prop"). Primary.
  random          fixed random B_l on every hidden layer, the last one too.
  backprop        L^l = (L^{l+1} * psi^{l+1}) @ W^{l+1} at the same step (arXiv 2402.15969,
                  Sec. III-C, Eq. 34). Upper reference. NOT local: never call it E-prop. Applied with
                  the F_kappa trace of the layer, so it equals the same-step chain rule only for kappa = 0.

Index check: the original forms its input trace with x^t (``x_in_bar`` already holds x^t when e_in
is built; the paper's "t-1 to t" switch for input synapses). Every feed-forward layer does the same:
the input of layer l is x^{l-1}(t), the spikes of the layer below at the same step.

The pre-reset membrane: ``snn.Leaky`` with its default ``reset_delay=True`` computes
``mem = beta*mem_prev + input - reset(mem_prev)*threshold`` and spikes at ``mem > threshold``
(snntorch 0.9.4, ``_neurons/leaky.py`` forward), applying the reset of step t at step t+1. The
returned ``mem`` is therefore the paper's v^t (Eq. 6), where psi is taken.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.fc_snn import FCSNN
from trainers.base_trainer import BaseTrainer
from trainers.eprop_trainer import EpropTrainer


class EpropFFTrainer(BaseTrainer):
    """E-prop for ``FCSNN`` with one or more hidden layers; see the module docstring."""

    SCHEDULES = ("batch",)
    FEEDBACKS = ("symmetric_last", "random", "backprop")

    # The framework's own sequence layout handling; it only reads self.batch_size and self.network.in_shape.
    normalize_sequence = EpropTrainer.normalize_sequence

    def __init__(
        self,
        network,
        lr: float,
        batch_size: int,
        seed: int | None = None,  # runtime.seed; ignored, the feedback matrices use the global RNG the framework seeds
        update_schedule: str | None = None,
        gamma: float | None = None,
        feedback: str = "symmetric_last",
        use_optimizer: bool = True,
        optimizer=None,
    ):
        super().__init__()
        self._init_schedule(update_schedule)
        if feedback not in self.FEEDBACKS:
            raise ValueError(f"EpropFFTrainer: feedback must be one of {self.FEEDBACKS}, got {feedback!r}.")
        if not isinstance(network, FCSNN) or not network.hidden_size:
            raise TypeError(
                f"EpropFFTrainer requires an FCSNN with at least one hidden layer; got {type(network).__name__}."
            )

        self.network = network
        self.lr = lr
        self.batch_size = batch_size
        self.feedback = feedback
        self.use_optimizer = use_optimizer
        self.gamma = gamma if gamma is not None else EpropTrainer.PAPER_DEFAULTS["gamma"]
        self.loss_fn = nn.CrossEntropyLoss()

        # Per hidden layer l: its weight [n_l, n_{l-1}], decay and threshold are the network's.
        self.n_hidden = len(network.hidden_size)
        self.alphas = [float(network.neurons[l].beta) for l in range(self.n_hidden)]
        self.thresholds = [float(network.neurons[l].threshold) for l in range(self.n_hidden)]
        self._weights = [syn.weight for syn in network.synapses]  # hidden layers, then W_out

        # Fixed random feedback B_l [n_l, n_classes], N(0, 1) unscaled as the authors' random e-prop
        # (IGITUGraz/eligibility_propagation, rd.randn); not trained, so Adam below never sees it.
        n_random = self.n_hidden - 1 if feedback == "symmetric_last" else self.n_hidden
        self.feedback_matrices = nn.ParameterList(
            nn.Parameter(torch.randn(network.hidden_size[l], network.n_classes), requires_grad=False)
            for l in range(n_random)
        )

        self._external_optimizer = optimizer
        self.optimizer = (optimizer or torch.optim.Adam(network.parameters(), lr=lr)) if use_optimizer else None

    @property
    def kappa(self) -> float:
        """κ (Eq. 28): the integrator head's decay, ``out_beta`` of the network."""
        return self.network.out_beta

    def _psi(self, mem: torch.Tensor, threshold: float) -> torch.Tensor:
        """Pseudo-derivative ψ = (γ/v_th) · max(0, 1 - |v - v_th| / v_th), as ``EpropTrainer._surrogate_gradient``.
        Copied (it reads a single self.threshold there; the original file stays untouched)."""
        return (self.gamma / threshold) * torch.clamp(1.0 - torch.abs((mem - threshold) / threshold), min=0.0)

    def _learning_signals(self, err: torch.Tensor, psis: list[torch.Tensor]) -> list[torch.Tensor]:
        """L^l [B, n_l] for every hidden layer l, from err [B, n_classes] (Eq. 4) and the step's psi^l."""
        w_out = self._weights[-1]
        if self.feedback == "backprop":
            # Top-down at the same step: L^l = (L^{l+1} * psi^{l+1}) @ W^{l+1}. Not local.
            signals = [err @ w_out]
            for l in range(self.n_hidden - 2, -1, -1):
                signals.insert(0, (signals[0] * psis[l + 1]) @ self._weights[l + 1])
            return signals
        signals = [err @ b.t() for b in self.feedback_matrices]
        if self.feedback == "symmetric_last":
            signals.append(err @ w_out)
        return signals

    @torch.no_grad()
    def train_sample(self, data: torch.Tensor, target: torch.Tensor):
        """One batch: forward through time with per-layer eligibility traces, one weight update at the end.

        Args:
            data:   [T, B, ...] or [B, T, ...] input.
            target: class indices [B].
        Returns:
            (loss, pred): CE on the summed readout (monitoring only) and predictions [B, 1].
        """
        data = self.normalize_sequence(data)
        if data.ndim > 3:
            data = data.flatten(start_dim=2)
        num_timesteps, batch_size, _ = data.shape
        onehot = F.one_hot(target, self.network.n_classes).float()

        self.network.reset()
        n_in = [w.shape[1] for w in self._weights[:-1]]
        n_out = [w.shape[0] for w in self._weights[:-1]]
        x_bar = [torch.zeros(batch_size, n, device=data.device) for n in n_in]  # F_α(x^{l-1})
        trace = [torch.zeros(batch_size, o, n, device=data.device) for o, n in zip(n_out, n_in)]  # F_κ(e^l)
        trace_out = torch.zeros(batch_size, n_out[-1], device=data.device)  # F_κ(z^last)
        grads = [torch.zeros_like(w) for w in self._weights]
        logits_sum = torch.zeros(batch_size, self.network.n_classes, device=data.device)

        for t in range(num_timesteps):
            spk_rec, mem_rec = self.network(data[t])
            logits = self.network.logits()
            logits_sum += logits
            err = F.softmax(logits, dim=1) - onehot

            psis = [self._psi(mem_rec[l], self.thresholds[l]) for l in range(self.n_hidden)]
            for l in range(self.n_hidden):
                x_in = data[t] if l == 0 else spk_rec[l - 1]  # x^{l-1} at step t, not t-1
                psi = psis[l]
                x_bar[l] = self.alphas[l] * x_bar[l] + x_in
                trace[l] = self.kappa * trace[l] + psi.unsqueeze(2) * x_bar[l].unsqueeze(1)
            trace_out = self.kappa * trace_out + spk_rec[self.n_hidden - 1]

            for l, signal in enumerate(self._learning_signals(err, psis)):
                grads[l] += torch.einsum("bj,bji->ji", signal, trace[l])
            grads[-1] += err.t() @ trace_out

        self._apply_grads(grads, batch_size)
        pred = self.network.predictions(self.network.logits()).unsqueeze(1)
        return self.loss_fn(logits_sum, target).detach(), pred

    def _apply_grads(self, grads: list[torch.Tensor], batch_size: int) -> None:
        """One weight update of the whole network from the given gradients (counts as one step)."""
        for w, g in zip(self._weights, grads):
            if self.optimizer is not None:
                w.grad = g
            else:
                w.data -= self.lr * g / batch_size
        if self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad()
        self._count_update()

    def reset(self) -> None:
        """Reset the network's neuron states."""
        self.network.reset()
