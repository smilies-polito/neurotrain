"""
E-prop on convolutional SNNs (``ConvSNN``), a bounded extension of ``EpropTrainer`` / ``EpropFFTrainer``.

    G. Bellec et al., "A solution to the learning dilemma for recurrent networks of spiking
    neurons," Nature Communications, vol. 11, no. 3625, 2020. DOI: 10.1038/s41467-020-17236-y

Boundary: the paper defines E-prop for one recurrent layer of fully connected synapses; Lin et al.
(arXiv 2402.01782, Sec. IV-A) note that "the e-prop method is currently limited to linear layers".
With shared conv kernels the per-synapse eligibility trace of Eq. 28, F_kappa(e_ji)(t), would have
one entry per (output neuron, kernel weight): B*C_out*H*W*C_in*k*k floats per layer. It cannot be stored.

The adaptation is an exact reordering of the sums of Eq. 28 (the update of one batch, made once at the end
of the sequence). For block l with input x (the input frame or the spikes of block l-1 at the same step),
c(t) = pool(conv(x(t))) the input current, v the pre-reset membrane, psi the pseudo-derivative and L the learning signal:

    eps(t)  = alpha*eps(t-1) + dc(t)/dW                    (Eq. 22, reset not differentiated, as the original)
    e(t)    = psi(t) * eps(t)                              (Eq. 23)
    dW      = sum_t L(t) * F_kappa(e)(t)                   (Eq. 28)
            = sum_t' [ dc(t')/dW ]^T  d~(t')               (exchange the sums twice), with
    L~(t)   = sum_{s>=t} kappa^(s-t) L(s)                  (learning signal, filtered backwards in time)
    d(t)    = psi(t) * L~(t)
    d~(t')  = sum_{t>=t'} alpha^(t-t') d(t)                (filtered backwards again)

and [dc(t')/dW]^T d~(t') is one conv weight-gradient, with max-unpooling by the switches of step t'.
This gives exactly E-prop's update, but it is not causal (the filters run backwards at the end of the
sequence), and it stores x, psi and the pool switches for the T steps.

Learning signal (Eq. 4), from err(t) = softmax(y(t)) - onehot (Eq. 29), y the running readout:
  symmetric_last  last conv block L = err @ W_fc (symmetric); earlier blocks L = err @ B_l^T, B_l fixed
                  random N(0, 1) [C_l*H_l*W_l, n_classes] as the authors' random e-prop. Primary.
  random          fixed random B_l on every block.
Readout: dW_fc = sum_t err(t)^T F_kappa(z_last)(t), as EpropFFTrainer.

``trace`` (variant, to measure what the exact non-causal form buys):
  exact   the reordering above: E-prop's update exactly. Primary.
  online  causal approximation: no kappa-filter on the hidden eligibility, and eps(t) replaced by the
          presynaptic trace x_bar(t) = alpha*x_bar(t-1) + x(t) routed through the pool switches of step t,
          so dW = sum_t [x_bar(t) -> conv-weight-grad] (psi(t) * L(t)), accumulated at every step: causal,
          and its memory does not grow with T.

The pre-reset membrane: ``snn.Leaky`` with ``reset_delay=True`` returns v^t before the reset of step t
(see ``eprop_ff_trainer.py``). The trainer walks the blocks itself (conv -> max-pool with indices -> LIF),
as ``ConvSNN.forward`` does, to keep the pool switches without recomputing the convolution.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.grad import conv2d_weight

from networks.conv_snn import ConvSNN
from trainers.base_trainer import BaseTrainer
from trainers.eprop_trainer import EpropTrainer


class EpropConvTrainer(BaseTrainer):
    """E-prop for ``ConvSNN``; see the module docstring."""

    SCHEDULES = ("batch",)
    FEEDBACKS = ("symmetric_last", "random")
    TRACES = ("exact", "online")

    def __init__(
        self,
        network,
        lr: float,
        batch_size: int,
        seed: int | None = None,  # runtime.seed; ignored, the feedback matrices use the global RNG the framework seeds
        update_schedule: str | None = None,
        gamma: float | None = None,
        feedback: str = "symmetric_last",
        trace: str = "exact",
        use_optimizer: bool = True,
        optimizer=None,
    ):
        super().__init__()
        self._init_schedule(update_schedule)
        if feedback not in self.FEEDBACKS:
            raise ValueError(f"EpropConvTrainer: feedback must be one of {self.FEEDBACKS}, got {feedback!r}.")
        if trace not in self.TRACES:
            raise ValueError(f"EpropConvTrainer: trace must be one of {self.TRACES}, got {trace!r}.")
        if not isinstance(network, ConvSNN):
            raise TypeError(f"EpropConvTrainer requires a ConvSNN; got {type(network).__name__}.")

        self.network = network
        self.lr = lr
        self.batch_size = batch_size
        self.feedback = feedback
        self.trace = trace
        self.use_optimizer = use_optimizer
        self.gamma = gamma if gamma is not None else EpropTrainer.PAPER_DEFAULTS["gamma"]
        self.loss_fn = nn.CrossEntropyLoss()

        n = network.n_blocks
        self.convs = [getattr(network, f"conv{i}") for i in range(1, n + 1)]
        self.pools = [getattr(network, f"pool{i}", None) for i in range(1, n + 1)]
        self.lifs = [getattr(network, f"lif{i}") for i in range(1, n + 1)]
        self.alphas = [float(lif.beta) for lif in self.lifs]
        self.thresholds = [float(lif.threshold) for lif in self.lifs]
        self._weights = [conv.weight for conv in self.convs] + [network.fc.weight]

        # Output shape [C, H, W] of every block, for the random feedback matrices.
        shapes, x = [], torch.zeros(1, *network.in_shape, device=network.fc.weight.device)
        with torch.no_grad():
            for conv, pool in zip(self.convs, self.pools):
                x = conv(x) if pool is None else pool(conv(x))
                shapes.append(tuple(x.shape[1:]))
        self.block_shapes = shapes

        # Fixed random feedback B_l [C*H*W, n_classes], N(0, 1) unscaled as in EpropFFTrainer; never trained.
        n_random = n - 1 if feedback == "symmetric_last" else n
        self.feedback_matrices = nn.ParameterList(
            nn.Parameter(torch.randn(int(torch.tensor(shapes[l]).prod()), network.n_classes), requires_grad=False)
            for l in range(n_random)
        )

        self.optimizer = (optimizer or torch.optim.Adam(network.parameters(), lr=lr)) if use_optimizer else None

    @property
    def kappa(self) -> float:
        """κ (Eq. 28): the integrator head's decay, ``out_beta`` of the network."""
        return self.network.out_beta

    def _psi(self, mem: torch.Tensor, threshold: float) -> torch.Tensor:
        """Pseudo-derivative ψ = (γ/v_th) · max(0, 1 - |v - v_th| / v_th), as ``EpropFFTrainer._psi``."""
        return (self.gamma / threshold) * torch.clamp(1.0 - torch.abs((mem - threshold) / threshold), min=0.0)

    def _feedback(self, l: int) -> torch.Tensor:
        """The matrix M_l [C*H*W, n_classes] with L_l = err @ M_l^T: W_fc^T for the symmetric last block, else B_l."""
        if self.feedback == "symmetric_last" and l == self.network.n_blocks - 1:
            return self.network.fc.weight.t()
        return self.feedback_matrices[l]

    @torch.no_grad()
    def train_sample(self, data: torch.Tensor, target: torch.Tensor):
        """One batch: forward through time, then one E-prop update (built at the end for trace=exact, step by step for online).

        Args:
            data:   [T, B, C, H, W] input, or [T, B, C*H*W] (reshaped to the network's in_shape).
            target: class indices [B].
        Returns:
            (loss, pred): CE on the summed readout (monitoring only) and predictions [B, 1].
        """
        num_timesteps, batch_size = data.shape[:2]
        data = data.reshape(num_timesteps, batch_size, *self.network.in_shape)
        n = self.network.n_blocks
        onehot = F.one_hot(target, self.network.n_classes).float()

        self.network.reset()
        online = self.trace == "online"
        # trace=exact keeps the input, ψ and the pool switches of block l at every step;
        # trace=online keeps only the presynaptic α-trace and accumulates its update at every step.
        xs = [[] for _ in range(n)]
        psis = [[] for _ in range(n)]
        idxs = [[] for _ in range(n)]
        x_bar = [0.0] * n
        errs = []
        grads = [torch.zeros_like(conv.weight) for conv in self.convs]
        trace_out = torch.zeros(batch_size, self.network.fc.in_features, device=data.device)  # F_κ(z_last)
        grad_fc = torch.zeros_like(self.network.fc.weight)
        logits_sum = torch.zeros(batch_size, self.network.n_classes, device=data.device)

        for t in range(num_timesteps):
            spk = data[t]
            step_x, step_psi, step_idx = [], [], []
            for l in range(n):
                x_bar[l] = self.alphas[l] * x_bar[l] + spk
                step_x.append(x_bar[l] if online else spk)
                cur = self.convs[l](spk)
                if self.pools[l] is not None:
                    k = self.pools[l].kernel_size
                    cur, idx = F.max_pool2d(cur, k, stride=k, return_indices=True)
                    step_idx.append([idx])
                else:
                    step_idx.append([])
                spk, mem = self.lifs[l](cur)
                step_psi.append(self._psi(mem, self.thresholds[l]))
            z_last = spk.flatten(1)
            _, logits = self.network.lif_out(self.network.fc(z_last))
            logits_sum += logits
            err = F.softmax(logits, dim=1) - onehot
            trace_out = self.kappa * trace_out + z_last
            grad_fc += err.t() @ trace_out

            if online:  # causal: the update of step t needs only step t's quantities and the α-trace
                for l in range(n):
                    signal = (err @ self._feedback(l).t()).reshape(batch_size, *self.block_shapes[l])
                    grads[l] += self._conv_weight_grad(l, step_x[l].unsqueeze(0), (step_psi[l] * signal).unsqueeze(0),
                                                       step_idx[l])
            else:
                errs.append(err)
                for l in range(n):
                    xs[l].append(step_x[l])
                    psis[l].append(step_psi[l])
                    idxs[l] += step_idx[l]

        if not online:
            # err filtered backwards by κ: L~_l(t) = err~(t) @ M_l^T for every block (L is linear in err).
            err_tilde = self._backward_filter(torch.stack(errs), self.kappa)
            for l in range(n):
                signal = (err_tilde @ self._feedback(l).t()).reshape(num_timesteps, batch_size, *self.block_shapes[l])
                delta = self._backward_filter(torch.stack(psis[l]) * signal, self.alphas[l])
                grads[l] = self._conv_weight_grad(l, torch.stack(xs[l]), delta, idxs[l])
        grads.append(grad_fc)

        self._apply_grads(grads, batch_size)
        pred = self.network.predictions(logits).unsqueeze(1)
        return self.loss_fn(logits_sum, target).detach(), pred

    @staticmethod
    def _backward_filter(seq: torch.Tensor, decay: float) -> torch.Tensor:
        """out(t) = sum_{s>=t} decay^(s-t) seq(s), over the leading time axis."""
        out = torch.empty_like(seq)
        acc = torch.zeros_like(seq[0])
        for t in range(seq.shape[0] - 1, -1, -1):
            acc = decay * acc + seq[t]
            out[t] = acc
        return out

    def _conv_weight_grad(self, l: int, x: torch.Tensor, delta: torch.Tensor, idx: list) -> torch.Tensor:
        """sum_t [dc(t)/dW]^T delta(t) for block l, all steps in one conv weight-gradient call.
        x [T, B, C_in, H, W]; delta [T, B, C, H', W'] at the block's (pooled) output."""
        conv = self.convs[l]
        flat_x = x.flatten(0, 1)
        flat_d = delta.flatten(0, 1)
        if self.pools[l] is not None:
            k = self.pools[l].kernel_size
            conv_hw = [(flat_x.shape[d] + 2 * conv.padding[i] - conv.kernel_size[i]) // conv.stride[i] + 1
                       for i, d in enumerate((-2, -1))]
            flat_d = F.max_unpool2d(flat_d, torch.stack(idx).flatten(0, 1), k, stride=k, output_size=conv_hw)
        return conv2d_weight(flat_x, conv.weight.shape, flat_d, stride=conv.stride, padding=conv.padding,
                             dilation=conv.dilation)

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
