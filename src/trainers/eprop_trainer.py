"""
E-prop (Eligibility Propagation) trainer for snnTorch-based RSNN networks.

Implements the e-prop learning algorithm for recurrent spiking neural networks
(RSNNs) using snnTorch neurons, following:

    G. Bellec et al., "A solution to the learning dilemma for recurrent networks
    of spiking neurons," Nature Communications, vol. 11, no. 3625, 2020.
    DOI: 10.1038/s41467-020-17236-y

    Reference TensorFlow implementation:
    https://github.com/IGITUGraz/eligibility_propagation

This module implements the *classification* variant of e-prop (Eq. 29) for
LIF neurons (Eqs. 6–7) and, when the network's hidden neuron is a ``RALIF``
(``networks.neurons``), for the paper's adaptive neuron (Eqs. 8–10) with its
slow eligibility traces (Eqs. 24–25). On any other neuron the LIF equations run.

Network interface contract (RSNN):
───────────────────────────────────────────────────────────────────────
  The trainer wraps an RSNN network that exposes:
    - forward(x) → (spk_rec, mem_rec)   single-timestep forward pass
        pre_reset_mem[0]: recurrent membrane before this step's reset (what ψ is taken at)
        spk_rec[0]: recurrent spikes z_j^t  [batch, n_rec]  (Eq. 7)
        mem_rec[0]: recurrent membrane v_j^t [batch, n_rec]  (Eq. 6)
        spk_rec[1], mem_rec[1]: spiking output layer (IGNORED by e-prop)
    - input_layers[0].weight             W^in  [n_rec, n_in]
    - recurrent_layers[0].recurrent.weight   W^rec [n_rec, n_rec]
    - fc_out.weight                      W^out [n_out, n_rec]
    - reset(device=...)                  reset all internal states
    - is_recurrent = True
    - in_shape, recurrent_dim, n_classes

  The trainer owns the analog readout (Eq. 11) and does NOT use the
  network's spiking output layer. This keeps the network general-purpose
  while the trainer implements e-prop-specific readout dynamics.
───────────────────────────────────────────────────────────────────────

Equation map (paper → code):
──────────────────────────────────────────────────────────────────────
  Paper Eq.  │ Description                        │ Code variable
─────────────┼────────────────────────────────────┼──────────────────
  Eq. 6      │ LIF membrane dynamics              │ v_t  (network.pre_reset_mem)
  Eq. 7      │ Spike generation z_j^t = H(v-θ)   │ z_t  (from network)
  Eq. 8–10   │ ALIF threshold adaptation          │ RALIF (network), A_t
  Eq. 11     │ Leaky analog readout               │ vo   (the network's head)
  Eq. 12     │ Low-pass filter F_α                │ x_in_bar, z_bar_prev
  Eq. 13–14  │ Eligibility vector recursion       │ ε via x_in_bar, z_bar
  Eq. 22     │ LIF ε_{ji} = F_α(z_i^t)           │ z_bar_prev
  Eq. 23     │ LIF e_{ji} = ψ_j · F_α(z_i)      │ e_in, e_rec
  Eq. 24     │ ALIF slow ε_{ji,a}                │ alif_eligibility_step
  Eq. 25     │ ALIF e_{ji} with β term            │ alif_eligibility_step
  Eq. 28     │ Kappa-smoothed traces F_κ(e)       │ trace_in/rec/out
  Eq. 29     │ Classification weight update       │ weight update block
  Eq. 4      │ Learning signal L_j^t              │ L_t
  Methods    │ Pseudo-derivative ψ_j^t            │ _surrogate_gradient(v, A)
──────────────────────────────────────────────────────────────────────

Where spikes z_t are used in the e-prop computation:
──────────────────────────────────────────────────────────────────────
  z_t (binary spikes from Eq. 7) feeds into three places:
    1. Analog readout (Eq. 11):  vo = κ·vo + z_t @ W_out^T   (the network's integrator head, κ = out_beta)
    2. Recurrent eligibility vector (Eq. 22):  z_bar_prev = F_α(z^{t-1})
       → z_t is added to z_bar AFTER computing e_rec at this timestep,
         so e_rec uses z^{t-1} as required by the paper.
    3. Output trace (Eq. 28):  trace_out = F_κ(z_t)
──────────────────────────────────────────────────────────────────────

Known deviations from the paper:
──────────────────────────────────────────────────────────────────────
  D1. No refractory period. The paper (Methods, below Eq. 7) specifies
      z_j^t = 0 for 2–5 ms after a spike, with ψ = 0 during that period.
      snnTorch's RLeaky does NOT implement refractoriness — the neuron
      can fire on consecutive timesteps. The pseudo-derivative naturally
      goes toward zero after a subtract-reset (since |v - v_th| is large),
      but this is not an exact refractory mask.

  D2. Eq. 6 coherence depends on snnTorch RLeaky internals. Verified:
      snnTorch RLeaky with reset_mechanism="subtract", reset_delay=False
      implements v^{t+1} = α·v^t + W_rec·z^t + W_in·x^{t+1} - z^t·v_th,
      which matches Eq. 6.

  D3. update_last / update_every are implementation extensions not in the
      paper. When active, the weight update deviates from the standard
      Eq. 29 which sums over ALL timesteps. Traces are always accumulated
      regardless, so the gradient direction is preserved but magnitude and
      timing differ. Documented inline.

  D4. Output weight gradient (Supp. Note 3). The paper derives
      ΔW^out_{kj} in Supplementary Note 3. Our implementation
      w_out_grad = err^T @ F_κ(z) follows the same structure as
      the TU Graz reference code (dloss_dw_out).
──────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.neurons import RALIF
from trainers.base_trainer import BaseTrainer


def alif_eligibility_step(psi, eps_v, eps_a, rho, beta_a):
    """One step of the ALIF eligibility trace (Bellec et al. 2020, Eqs. 24–25), for one weight matrix.

        e_ji^t       = ψ_j^t · (ε_v,ji^t − β_a · ε_a,ji^t)
        ε_a,ji^{t+1} = ψ_j^t · ε_v,ji^t + (ρ − ψ_j^t · β_a) · ε_a,ji^t

    ε_v^t is the membrane's filtered presynaptic trace at this step and ε_a^t the slow adaptation
    trace *before* this step's update (it is d b_t / d W_ji).

    Args:
        psi:   ψ^t [B, n_rec].
        eps_v: ε_v^t [B, n_pre] (``x_in_bar`` for the input matrix, ``z_bar_prev`` for the recurrent one).
        eps_a: ε_a^t [B, n_rec, n_pre].
    Returns:
        (e^t, ε_a^{t+1}), both [B, n_rec, n_pre].
    """
    psi = psi.unsqueeze(2)
    eps_v = eps_v.unsqueeze(1)
    e = psi * (eps_v - beta_a * eps_a)
    eps_a_next = psi * eps_v + (rho - psi * beta_a) * eps_a
    return e, eps_a_next


class EpropTrainer(BaseTrainer):
    """
    E-prop trainer for RSNN networks, implementing online weight updates.

    Currently supports:
      - LIF neurons (Eqs. 6–7) with eligibility traces from Eq. 22–23
      - ALIF neurons (Eqs. 8–10, ``networks.neurons.RALIF``) with slow eligibility traces (Eqs. 24–25)
      - Classification via cross-entropy (Eq. 29)
      - Symmetric e-prop (B_{jk} = W^out_{kj})

    Does NOT yet support:
      - Random e-prop or adaptive e-prop feedback
      - Reward-based e-prop (Eq. 5, 36–37)
    """

    # Paper value kept by the trainer (Bellec et al. 2020, Methods). α, κ and v_th are the network's.
    PAPER_DEFAULTS = {
        "gamma":   0.3,       # pseudo-derivative dampening (Methods)
    }

    SCHEDULES = ("batch", "step")
    NEURONS = ("lif", "ralif", "rsynaptic")  # ralif: the paper ALIF traces; rsynaptic: keeps the LIF trace

    def __init__(
        self,
        network,
        lr: float,
        batch_size: int,
        seed: int | None = None,  # runtime.seed; ignored if unused
        update_schedule: str | None = None,  # 'batch' or 'step'; None = default (FW8)
        gamma: float = None,
        quant: bool = False,
        use_optimizer: bool = True,
        optimizer=None,
        update_last: bool = False,
        update_every: int = 1,
        seq_batch_size: int = 1,
    ):
        """
        Initialize e-prop trainer.

        α, κ and v_th are the network's (the hidden layer's decay and threshold, the head's
        ``out_beta``), so the eligibility traces and the pseudo-derivative belong to the dynamics
        that actually ran. Only the pseudo-derivative dampening γ_pd is the trainer's own.

        Args:
            network:    RSNN network instance.
            lr:         Learning rate η.
            batch_size: Batch size.
            gamma:      Pseudo-derivative dampening γ_pd (default: 0.3, Methods).
            use_optimizer: If True, apply e-prop gradients through an optimizer (Adam by default). If False, apply pure online synaptic updates directly to the weight tensors.
            optimizer:  Optional optimizer instance to use when use_optimizer=True.
            update_last:  If True, only update weights at last timestep [D3].
            update_every: Update weights every N timesteps [D3].
        """
        super().__init__()
        self._init_schedule(update_schedule)
        self.network = network
        self.lr = lr
        self.batch_size = batch_size
        self.quant = quant
        self.use_optimizer = use_optimizer
        self.update_last = update_last
        self.update_every = update_every
        self.seq_batch_size = seq_batch_size

        # ── Validate network ──
        if not (hasattr(network, "is_recurrent") and network.is_recurrent):
            raise TypeError(
                "EpropTrainer requires a recurrent RSNN; "
                f"got network={type(network).__name__}."
            )
        if hasattr(network, "hidden_size") and len(network.hidden_size) != 1:
            raise ValueError(
                "EpropTrainer currently supports only single-layer recurrent RSNNs."
            )

        # ── E-prop algorithm parameters ──
        # α — the hidden layer's membrane decay (Eq. 6, 22); v_th — its threshold (pseudo-derivative);
        # κ — the head's decay out_beta (Eq. 11, 28). All three come from the network.
        rlif = network.recurrent_layers[0]
        self.alpha = float(rlif.beta)
        self.threshold = float(rlif.threshold)
        # γ_pd — dampening factor for pseudo-derivative (Methods, below Eq. 9)
        self.gamma = gamma if gamma is not None else self.PAPER_DEFAULTS["gamma"]

        # ALIF (Eqs. 8–10): β_a and ρ are the neuron's own, like α and v_th.
        self.adaptive = isinstance(rlif, RALIF)
        if self.adaptive:
            self.beta_a = float(rlif.beta_a)
            self.rho = float(rlif.rho)

        # ── Loss function for monitoring ──
        # [Point 1] The paper uses cross-entropy E = -Σ_{t,k} π*_k log π_k
        # for classification. The e-prop weight update (Eq. 29) uses the
        # gradient (π_k - π*_k), which is implemented directly — the loss
        # function here is only for monitoring/reporting, NOT for computing
        # gradients. We use cross-entropy to match the paper's loss definition.
        self.loss_fn = nn.CrossEntropyLoss()

        # ── Resolve weight references from RSNN ──
        self._w_in = network.input_layers[0].weight          # [n_rec, n_in]

        if hasattr(rlif, "recurrent") and hasattr(rlif.recurrent, "weight"):
            self._w_rec = rlif.recurrent.weight               # [n_rec, n_rec]
        else:
            raise AttributeError(
                f"Cannot find recurrent weight in {type(rlif).__name__}. "
                f"Expected .recurrent.weight (snnTorch RLeaky)."
            )

        self._w_out = network.fc_out.weight                   # [n_out, n_rec] (the head's weight)

        # ── Optimizer / update mode ──
        # If use_optimizer is False, weight updates are applied directly
        # as pure online e-prop, i.e. W ← W - η·grad/batch_size per timestep.
        # If use_optimizer is True, the computed gradients are injected into
        # an optimizer step (Adam by default), which yields a hybrid training
        # recipe rather than the paper's pure online rule.
        self._external_optimizer = optimizer
        self.use_optimizer = use_optimizer
        if use_optimizer:
            self.optimizer = optimizer or torch.optim.Adam(network.parameters(), lr=lr)
        else:
            self.optimizer = None

    @property
    def kappa(self) -> float:
        """κ (Eq. 11, 28): the integrator head's decay, ``out_beta`` of the network."""
        return self.network.out_beta

    # ══════════════════════════════════════════════════════════════════════
    #  Single-timestep forward pass for e-prop
    # ══════════════════════════════════════════════════════════════════════

    def _eprop_step(self, x: torch.Tensor):
        """
        Run one timestep: recurrent dynamics via network, analog readout in trainer.

        1. Calls network.forward(x) → recurrent spikes z_t and membrane v_t
           (Eqs. 6–7). [Point 4: verified that snnTorch RLeaky with
           reset_mechanism="subtract" and reset_delay=False matches Eq. 6.]
           The network's spiking output layer also executes but is IGNORED.

        2. Computes analog readout (Eq. 11):
              y_k^t = κ · y_k^{t-1} + Σ_j W^out_{kj} · z_j^t + b_k^out

        Args:
            x:  Input [batch, n_in] (flattened)

        Returns:
            z_t: Recurrent spikes z_j^t ∈ {0,1} [batch, n_rec]  (Eq. 7)
            v_t: Recurrent membrane v_j^t [batch, n_rec]          (Eq. 6)
            a_t: Threshold A_t (v_th for LIF, Eq. 8 for ALIF)
            vo:  Updated analog readout y_k^t [batch, n_out]      (Eq. 11)
        """
        # Reshape flat input to network's expected in_shape if spatial
        in_shape = self.network.in_shape
        if len(in_shape) > 1:
            x_net = x.view(x.shape[0], *in_shape)
        else:
            x_net = x

        # [Point 4] Recurrent dynamics (Eqs. 6–7)
        # snnTorch RLeaky (reset_mechanism="subtract", reset_delay=False):
        #   v_j^{t+1} = α·v_j^t + W_rec·z^t + W_in·x^{t+1} - z_j^t·v_th
        #   z_j^{t+1} = H(v_j^{t+1} - v_th)
        # This matches Eq. 6–7. Note: NO refractory period [D1].
        spk_rec, mem_rec = self.network(x_net)

        z_t = spk_rec[0]   # spikes z_j^t ∈ {0,1}  [batch, n_rec]
        # membrane v_j^t BEFORE this step's reset (the paper's v^t; the pseudo-derivative is taken here)
        v_t = self.network.pre_reset_mem[0]   # [batch, n_rec]
        # the threshold this step fired against: A_t (Eq. 8) for ALIF, v_th for LIF
        a_t = self.network.recurrent_layers[0].adaptive_threshold.detach() if self.adaptive else self.threshold

        # [Point 2] Analog readout (Eq. 11):
        #   y_k^t = κ · y_k^{t-1} + Σ_j W^out_{kj} · z_j^t + b_k^out
        # Computed by the network's integrator head: its membrane is the readout y^t.
        return z_t, v_t, a_t, self.network.logits().detach()

    # ══════════════════════════════════════════════════════════════════════
    #  Pseudo-derivative  (Methods section, between Eqs. 9 and 10)
    # ══════════════════════════════════════════════════════════════════════

    def _surrogate_gradient(self, mem: torch.Tensor, threshold_now) -> torch.Tensor:
        """
        Pseudo-derivative ψ_j^t (Methods, "Gradient descent for RSNNs"):

            ψ_j^t = (γ_pd / v_th) · max(0, 1 - |v_j^t - A_j^t| / v_th)

        Triangular surrogate centered at the threshold the neuron fired against, ``threshold_now``
        (A_j^t for ALIF; v_th for LIF, where this is the paper's LIF form), peak value γ_pd/v_th.

        [Point 3] Refractory mask: The paper specifies ψ = 0 during the
        refractory period (2–5 ms after each spike). snnTorch's RLeaky does
        NOT implement refractoriness [D1]. After a subtract-reset, the
        membrane drops below threshold, so |v - v_th| is typically > v_th
        and the max(0, ...) clamp gives ψ ≈ 0 naturally. This is approximate
        — not an exact refractory mask — but functionally similar for the
        subtract-reset mechanism used here.
        """
        return (self.gamma / self.threshold) * torch.clamp(
            1.0 - torch.abs((mem - threshold_now) / self.threshold),
            min=0.0,
        )

    # ══════════════════════════════════════════════════════════════════════
    #  Entry point
    # ══════════════════════════════════════════════════════════════════════

    def normalize_sequence(self, data: torch.Tensor, timesteps: int | None = None) -> torch.Tensor:
        """Convert input sequence to trainer layout [T, B, n_in]."""
        if data.dim() == 5:
            if timesteps is not None:
                if data.size(0) == timesteps:
                    return data.flatten(start_dim=2)
                if data.size(1) == timesteps:
                    return data.transpose(0, 1).flatten(start_dim=2)
            if data.size(0) == self.batch_size:
                return data.transpose(0, 1).flatten(start_dim=2)
            return data.flatten(start_dim=2)

        if data.dim() == 4 and data.shape[2:] == self.network.in_shape:
            if timesteps is not None:
                if data.size(0) == timesteps:
                    return data
                if data.size(1) == timesteps:
                    return data.transpose(0, 1)
            if data.size(0) == self.batch_size:
                return data.transpose(0, 1)
            return data

        if data.dim() == 3:
            if timesteps is not None:
                if data.size(0) == timesteps:
                    return data
                if data.size(1) == timesteps:
                    return data.transpose(0, 1)
            if data.size(0) == self.batch_size:
                return data.transpose(0, 1)
            return data

        raise ValueError(
            f"Unexpected data shape {tuple(data.shape)}; expected [T, B, ...] or [B, T, ...]."
        )

    def train_sample(self, data: torch.Tensor, target: torch.Tensor):
        """
        Train on a single batch using recurrent e-prop with online updates.

        Args:
            data:   Input tensor [T, B, ...] — flattened to [T, B, n_in] if needed
            target: Target class labels [B] (integer indices)

        Returns:
            loss: Scalar cross-entropy loss (for monitoring, Eq. 29's loss)
            pred: Predicted class indices [B, 1]
        """
        data = self.normalize_sequence(data)
        if data.ndim > 3:
            data = data.flatten(start_dim=2)

        num_timesteps, batch_size, _ = data.shape
        device = data.device
        n_out = self.network.n_classes

        # One-hot encode targets for classification (Eq. 29: π*_k)
        tgt_onehot = torch.zeros(batch_size, n_out, device=device)
        tgt_onehot.scatter_(1, target.view(-1, 1), 1.0)
        return self._train_recurrent_online(data, tgt_onehot, target)

    # ══════════════════════════════════════════════════════════════════════
    #  Core e-prop loop
    # ══════════════════════════════════════════════════════════════════════

    @torch.no_grad()
    def _train_recurrent_online(
        self,
        data: torch.Tensor,
        tgt_onehot: torch.Tensor,
        target_indices: torch.Tensor,
    ):
        """
        Online recurrent e-prop for classification (LIF, Eq. 29).

            ΔW_{ji} = -η Σ_t L_j^t · ē_{ji}^t

        where L_j^t = Σ_k W^out_{kj} · (π_k^t - π*_k^t)  (Eq. 4, symmetric)
        and   ē_{ji}^t = F_κ(ψ_j^t · F_α(z_i^{t-1}))     (Eqs. 22–23, 28)

        [Point 6] When update_last=True or update_every>1, weight updates
        occur only at selected timesteps. This deviates from Eq. 29 which
        sums over all t. Eligibility traces are ALWAYS accumulated to
        preserve temporal information; only the weight modification step
        is gated. This is an implementation extension [D3].
        """
        num_timesteps, batch_size, _ = data.shape
        device = data.device

        n_in = data.shape[2]
        n_rec = self.network.hidden_size[0]
        n_out = self.network.n_classes

        # Reset all neuron states: v_j^0 = 0, z_j^0 = 0
        self.network.reset(device=device)

        if self.use_optimizer and self.optimizer is not None:
            self.optimizer.zero_grad()

        # ── Eligibility vectors (Eq. 22): pre-synaptic filtered traces ──
        x_in_bar = torch.zeros(batch_size, n_in, device=device)    # F_α(x_i^t)
        z_bar_prev = torch.zeros(batch_size, n_rec, device=device) # F_α(z_i^{t-1})

        # ── Kappa-smoothed eligibility traces (Eq. 28) ──
        trace_in = torch.zeros(batch_size, n_rec, n_in, device=device)   # F_κ(e^in)
        trace_rec = torch.zeros(batch_size, n_rec, n_rec, device=device) # F_κ(e^rec)
        trace_out = torch.zeros(batch_size, n_rec, device=device)        # F_κ(z_j^t)

        # ALIF slow eligibility traces ε_a (Eq. 24), zero at sequence start
        if self.adaptive:
            eps_a_in = torch.zeros(batch_size, n_rec, n_in, device=device)
            eps_a_rec = torch.zeros(batch_size, n_rec, n_rec, device=device)

        # Analog readout membrane y_k^t (Eq. 11) is the network head's membrane.
        vo_sum = None
        acc = None  # summed gradients over the sequence, for update_schedule "batch"

        for t in range(num_timesteps):

            # ── Forward: z_t (spikes, Eq. 7), v_t (membrane, Eq. 6), vo (Eq. 11) ──
            z_t, v_t, a_t, vo = self._eprop_step(data[t])

            vo_sum = vo.clone() if vo_sum is None else (vo_sum + vo)

            # STEP 1: Pseudo-derivative ψ_j^t (Methods, below Eq. 9)
            # [Point 3] No explicit refractory mask — see _surrogate_gradient docstring
            h_t = self._surrogate_gradient(v_t, a_t)

            # STEP 2: Eligibility vectors (Eq. 22)
            x_in_bar = self.alpha * x_in_bar + data[t]       # F_α(x_i^t)
            # z_bar_prev holds F_α(z^{t-1}) — use BEFORE updating with z_t

            # STEP 3: Eligibility traces. LIF (Eq. 23): e = ψ · ε. ALIF (Eqs. 24–25): e = ψ · (ε_v − β_a · ε_a),
            # then ε_a advances to t+1. Indexing: ε_v^t is x_in_bar (already holds x^t) and z_bar_prev
            # (z^{t-1}); ε_a^t is the state before this step's update, as in the equations.
            if self.adaptive:
                e_in, eps_a_in = alif_eligibility_step(h_t, x_in_bar, eps_a_in, self.rho, self.beta_a)
                e_rec, eps_a_rec = alif_eligibility_step(h_t, z_bar_prev, eps_a_rec, self.rho, self.beta_a)
            else:
                e_in = h_t.unsqueeze(2) * x_in_bar.unsqueeze(1)    # [B, n_rec, n_in]
                e_rec = h_t.unsqueeze(2) * z_bar_prev.unsqueeze(1)  # [B, n_rec, n_rec]

            # STEP 4: Update z_bar for next timestep
            z_bar_prev = self.alpha * z_bar_prev + z_t


            # STEP 5: Kappa-smoothed traces (Eq. 28 / Supp. Note 3)
            trace_in = self.kappa * trace_in + e_in
            trace_rec = self.kappa * trace_rec + e_rec
            # [Point 7] Output trace: F_κ(z_j^t) — matches TU Graz reference
            # (pre_term_w_out = exp_convolve(z, decay=readout_decay))
            trace_out = self.kappa * trace_out + z_t

            # ── Skip weight update if not at update timestep [D3] ──
            do_update = True
            if self.update_last and t < num_timesteps - 1:
                do_update = False
            if not ((t + 1) % self.update_every == 0):
                do_update = False
            if not do_update:
                continue

            # STEP 6: Error signal (Eq. 29)
            # π_k^t = softmax(y_k^t), err = π_k^t - π*_k^t
            yo_t = F.softmax(vo, dim=1)
            err_t = yo_t - tgt_onehot

            # STEP 7: Learning signal (Eq. 4, symmetric e-prop)
            # L_j^t = Σ_k W^out_{kj} · (π_k^t - π*_k^t)
            L_t = err_t @ self._w_out

            # STEP 8: Weight gradients (Eq. 29)
            w_in_grad_t = torch.einsum("br,bri->ri", L_t, trace_in)
            w_rec_grad_t = torch.einsum("br,brj->rj", L_t, trace_rec)
            # [Point 7] Output weight gradient (Supp. Note 3):
            # ΔW^out_{kj} = Σ_b,t err_k · F_κ(z_j) = err^T @ trace_out
            w_out_grad_t = (err_t.t() @ trace_out)

            # STEP 9: Apply updates. `step`: now, every update timestep (the paper's online
            # rule). `batch`: add to the running sum; one step follows the loop (FW8b).
            grads_t = (w_in_grad_t, w_rec_grad_t, w_out_grad_t)
            if self.update_schedule == "step":
                self._apply_grads(*grads_t, batch_size)
            else:
                acc = grads_t if acc is None else tuple(a + g for a, g in zip(acc, grads_t))

        if acc is not None:  # batch: the eligibilities ran forward in time, one step on their sum
            self._apply_grads(*acc, batch_size)

        # ── Final prediction and monitoring loss ──
        with torch.no_grad():
            pred = self.network.predictions(self.network.logits()).unsqueeze(1)
            # [Point 1] Cross-entropy loss for monitoring, matching paper's
            # E = -Σ_{t,k} π*_k log π_k. We compute it on the accumulated
            # output vo_sum as a summary statistic. Note: the actual e-prop
            # weight updates do NOT use this loss — they use (π_k - π*_k)
            # directly from Eq. 29.
            loss = self.loss_fn(vo_sum, target_indices)

        return loss.detach(), pred

    def _apply_grads(self, w_in_grad, w_rec_grad, w_out_grad, batch_size: int) -> None:
        """One weight update of the whole network from the given gradients (counts as one step)."""
        if self.use_optimizer and self.optimizer is not None:
            self._w_in.grad = w_in_grad
            self._w_rec.grad = w_rec_grad
            self._w_out.grad = w_out_grad
            self.optimizer.step()
            self.optimizer.zero_grad()
        else:
            self._w_in.data -= self.lr * w_in_grad / batch_size
            self._w_rec.data -= self.lr * w_rec_grad / batch_size
            self._w_out.data -= self.lr * w_out_grad / batch_size
        self._count_update()

    def set_optimizer_mode(self, use_optimizer: bool, optimizer=None):
        """Switch between pure online updates and optimizer-based updates."""
        self.use_optimizer = use_optimizer
        self._external_optimizer = optimizer
        if use_optimizer:
            self.optimizer = optimizer or self.optimizer or torch.optim.Adam(
                self.network.parameters(), lr=self.lr
            )
        else:
            self.optimizer = None

    def reset(self, device: torch.device | None = None):
        """Reset all neuron states in the network, optionally moving them to a device."""
        self.network.reset(device=device)

    def to(self, device):
        """Move trainer and network to device, recreating optimizer if needed."""
        super().to(device)
        if self.use_optimizer and self._external_optimizer is None:
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr)
        return self