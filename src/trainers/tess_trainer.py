"""
TESS (Temporally and Spatially local learning rule for spiking networks) trainer.

Apolinario, Roy, Frenkel, "TESS: A Scalable Temporally and Spatially Local Learning Rule for Spiking
Neural Networks", IJCNN 2025 (Sec. III, Algorithm 1, Sec. IV-A2). Reference implementation: sparc repo,
branch developer (the paper is the authority where they differ).

Every hidden layer learns from its own spikes only: a fixed square-wave matrix B_l projects them to class
scores, the cross-entropy of those scores gives a local learning signal m, and the weight update combines
m with a presynaptic trace (Eq. 5) and a postsynaptic trace of the surrogate derivative (Eq. 7). Nothing
travels between layers. The integrator head learns from the exact cross-entropy of its membrane.

Supported networks: fc_snn, conv_snn, vgg9 (feed-forward, Leaky neurons only). One optimizer step per batch.
"""

from __future__ import annotations

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks._components import LeakyIntegrator
from networks.base_snn import predictions
from trainers.base_trainer import BaseTrainer


class TESSTrainer(BaseTrainer):
    """Layer-local TESS updates on a feed-forward network of Leaky neurons."""

    SCHEDULES = ("batch",)  # Algorithm 1: the update is summed over time and applied once per sequence

    def __init__(
        self,
        network: nn.Module,                  # fc_snn, conv_snn or vgg9
        lr: float,                           # Adam learning rate
        batch_size: int,                     # unused; part of the shared trainer contract
        seed: int | None = None,             # unused: the projection B is deterministic
        update_schedule: str | None = None,  # only 'batch'
        lambda_pre: float = 0.5,             # presynaptic trace decay (Eq. 5)
        lambda_post: float = 0.2,            # postsynaptic trace decay (Eq. 7)
        alpha_post: float = 1.0,             # weight of the postsynaptic term (Eq. 12)
        psi_scale: float = 0.3,              # height of the triangular surrogate derivative
        lsg_pool_size: int = 2,              # side of the pooled map feeding B on conv layers
        burn_in: int = 0,                    # t_l: steps that update traces but not weights
    ):
        super().__init__()
        self._init_schedule(update_schedule)
        if not (0.0 <= lambda_pre <= 1.0 and 0.0 <= lambda_post <= 1.0):
            raise ValueError("TESS: lambda_pre and lambda_post must be in [0, 1].")
        if lsg_pool_size < 1:
            raise ValueError("TESS: lsg_pool_size must be >= 1.")
        if burn_in < 0:
            raise ValueError("TESS: burn_in must be >= 0.")
        self.network = network
        self.lr = float(lr)
        self.lambda_pre = float(lambda_pre)
        self.lambda_post = float(lambda_post)
        self.alpha_post = float(alpha_post)
        self.psi_scale = float(psi_scale)
        self.lsg_pool_size = int(lsg_pool_size)
        self.burn_in = int(burn_in)

        self._hidden, self._head, self._head_leak, self._head_input = self._discover_layers()
        for m in network.modules():
            if isinstance(m, snn.SpikingNeuron) and type(m) is not snn.Leaky:
                raise ValueError(f"TESS is written for Leaky neurons; got {type(m).__name__}")
        for i, (weight, _pool, _lif) in enumerate(self._hidden):
            width = weight.out_features if isinstance(weight, nn.Linear) else weight.out_channels * self.lsg_pool_size ** 2
            self.register_buffer(f"B{i}", self._square_wave(network.n_classes, width))

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr)
        self.last_local_losses: list[float] = []

    # ------------------------------------------------------------------ training

    def train_sample(self, data: torch.Tensor, target: torch.Tensor):
        """data [T, B, ...], target [B]: one sequence, one optimizer step."""
        n_steps = int(data.shape[0])
        if self.burn_in >= n_steps:
            raise ValueError(f"TESS: burn_in ({self.burn_in}) must be smaller than T ({n_steps}).")
        self.network.reset()
        self.optimizer.zero_grad(set_to_none=True)

        seen = {}  # LIF module -> (spikes, membrane) of the current step
        hooks = [lif.register_forward_hook(lambda m, _i, out: seen.__setitem__(m, out))
                 for _w, _p, lif in self._hidden]
        pre_trace = [None] * len(self._hidden)
        post_trace = [None] * len(self._hidden)
        last_psi = [None] * len(self._hidden)
        head_trace = None
        losses = [[] for _ in range(len(self._hidden) + 1)]
        try:
            for t in range(n_steps):
                with torch.no_grad():
                    spk_rec, mem_rec = self.network(data[t])
                inputs = self._hidden_inputs(data[t], spk_rec)
                counted = t >= self.burn_in
                for i, (weight, pool, lif) in enumerate(self._hidden):
                    x = inputs[i]
                    spk, mem = (v.detach() for v in seen[lif])
                    psi = self._psi(mem, lif.threshold)
                    pre_trace[i] = self._decay(pre_trace[i], self.lambda_pre, x)
                    previous_psi = torch.zeros_like(psi) if last_psi[i] is None else last_psi[i]
                    post_trace[i] = self._decay(post_trace[i], self.lambda_post, previous_psi)
                    last_psi[i] = psi
                    signal, loss = self._learning_signal(spk, getattr(self, f"B{i}"), target)
                    if counted:
                        losses[i].append(loss)
                        self._accumulate(weight, pool, signal * psi, pre_trace[i], signal * post_trace[i], x)
                head_trace = self._decay(head_trace, self._head_leak, self._head_input(inputs[-1]))
                if counted:
                    z = mem_rec[-1].detach().requires_grad_()
                    with torch.enable_grad():
                        loss = F.cross_entropy(z, target)
                        error = torch.autograd.grad(loss, z)[0]
                        self._add_grad(self._head, (error * self._head_current(head_trace)).sum())
                    losses[-1].append(loss.detach())
        finally:
            for h in hooks:
                h.remove()

        self._check_finite()
        self.optimizer.step()
        self._count_update()
        self.optimizer.zero_grad(set_to_none=True)

        self.last_local_losses = [float(torch.stack(v).mean()) for v in losses]
        pred = predictions(self.network.logits()).unsqueeze(1)
        return torch.stack(losses[-1]).mean(), pred

    def reset(self) -> None:
        self.network.reset()
        self.optimizer.zero_grad(set_to_none=True)

    # ------------------------------------------------------------------ the rule

    def _learning_signal(self, spk, B, target):
        """m = dCE(B o, y)/do for the layer's own spikes o (Eq. 9), and the CE itself."""
        with torch.enable_grad():
            s = spk.requires_grad_()
            scores = F.adaptive_avg_pool2d(s, self.lsg_pool_size).flatten(1) if s.dim() == 4 else s
            loss = F.cross_entropy(scores @ B.T, target)
            return torch.autograd.grad(loss, s)[0], loss.detach()

    def _accumulate(self, weight, pool, g_pre, q, g_post, x):
        """Add the Eq. 10-12 update of one layer to its .grad: by linearity of the layer in its input,
        sum(g_pre * L(q)) + alpha * sum(g_post * L(x)) has exactly that weight gradient.
        With a max-pool between the layer and its LIF, g_pre and g_post go back through the max of L(x)."""
        if pool is not None:
            if not isinstance(pool, nn.MaxPool2d):
                raise ValueError(f"TESS: a pre-LIF pool must be MaxPool2d, got {type(pool).__name__}.")
            with torch.no_grad():
                current = weight(x)
                _, idx = F.max_pool2d(current, pool.kernel_size, pool.stride, return_indices=True)
                g_pre, g_post = (F.max_unpool2d(g, idx, pool.kernel_size, pool.stride, output_size=current.shape[-2:])
                                 for g in (g_pre, g_post))
        with torch.enable_grad():
            objective = (g_pre * weight(q)).sum() + self.alpha_post * (g_post * weight(x)).sum()
            self._add_grad(weight, objective)

    def _head_current(self, trace):
        """The head's current for an input trace. LeakyIntegrator.forward overwrites its membrane, so put it back."""
        if not isinstance(self._head, LeakyIntegrator):
            return self._head(trace)
        mem = self._head.mem
        out = self._head(trace)
        self._head.mem = mem
        return out

    def _add_grad(self, module, objective):
        grads = torch.autograd.grad(objective, list(module.parameters()))
        for p, g in zip(module.parameters(), grads):
            p.grad = g if p.grad is None else p.grad + g

    def _psi(self, mem, threshold):
        return self.psi_scale * (1.0 - (mem - threshold).abs()).clamp(min=0.0)

    @staticmethod
    def _decay(trace, leak, x):
        return x if trace is None else leak * trace + x

    def _check_finite(self) -> None:
        for name, p in self.network.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise FloatingPointError(f"TESS: non-finite gradient in {name}; the run has diverged.")

    # ------------------------------------------------------------------ network layout

    def _discover_layers(self):
        """(hidden, head, head_leak, head_input): hidden = [(weight module, pre-LIF pool or None, LIF)] in forward
        order, head = the module producing the head current, head_leak = the head's own membrane decay,
        head_input = maps the last hidden layer's spikes to the head's input."""
        net = self.network
        if hasattr(net, "input_layers"):
            raise ValueError("TESS is feed-forward only (the paper's LIF has no recurrent weights); "
                             "got a recurrent network.")
        if hasattr(net, "synapses"):  # FCSNN
            hidden = [(w, None, lif) for w, lif in zip(net.synapses[:-1], net.neurons[:-1])]
            return hidden, net.synapses[-1], net.out_beta, lambda spk: spk
        if hasattr(net, "conv1") and hasattr(net, "lif_out"):  # ConvSNN: conv -> pool -> LIF
            hidden = [(getattr(net, f"conv{i}"), getattr(net, f"pool{i}", None), getattr(net, f"lif{i}"))
                      for i in range(1, net.n_blocks + 1)]
            return hidden, net.fc, net.out_beta, lambda spk: spk.flatten(1)
        if hasattr(net, "conv1") and hasattr(net, "head"):  # VGG9: conv -> LIF -> (scale, pool)
            hidden = [(getattr(net, f"conv{i}"), None, getattr(net, f"lif{i}"))
                      for i in range(1, len(net._cfg.channels) + 1)]
            if isinstance(net.head, LeakyIntegrator):
                return hidden, net.head, net.head.leak, lambda spk: spk.flatten(1)
            return hidden, net.head, 0.0, lambda spk: net.global_pool(spk).flatten(1)
        raise ValueError(f"TESS supports fc_snn, conv_snn and vgg9; got {type(net).__name__}.")

    def _hidden_inputs(self, x_t, spk_rec):
        """Input of every hidden layer, then of the head, at this step: the previous layer's spikes."""
        if isinstance(self._hidden[0][0], nn.Linear):
            x_t = x_t.reshape(x_t.shape[0], -1)
        return [x_t, *spk_rec[:-1]]

    def _square_wave(self, n_classes: int, width: int) -> torch.Tensor:
        """The fixed projection B_l (C x D_l): square waves of increasing frequency, as in sparc."""
        freqs = torch.linspace(50, 512, n_classes)
        return torch.sign(torch.sin(freqs[:, None] * torch.arange(width)[None, :])) / width
