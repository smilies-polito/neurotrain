"""
BPTT trainer wrapping snnTorch's built-in backprop functions.

This is a thin wrapper around snnTorch's BPTT functionality to match
the BaseTrainer interface for fair algorithm comparison.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.base_snn import predictions
from trainers.base_trainer import BaseTrainer


class BPTTTrainer(BaseTrainer):
    """
    BPTT (Backpropagation Through Time) trainer using snnTorch's functional API.
    
    This trainer uses standard gradient-based optimization with surrogate gradients
    for the non-differentiable spike function. It serves as a baseline for comparing
    against local learning rules like STSF.
    
    Attributes:
        network: FCNetwork instance to train
        lr: Learning rate
        batch_size: Batch size for training
        optimizer: PyTorch optimizer instance
        loss_fn: snnTorch loss function
    """

    SCHEDULES = ("batch",)
    NEURONS = ("lif", "alif", "synaptic", "alpha", "ralif", "rsynaptic")  # autograd through any of these neurons

    def __init__(
        self,
        network: nn.Module,
        lr: float,
        batch_size: int,
        seed: int | None = None,  # runtime.seed; ignored if unused
        update_schedule: str | None = None,  # 'batch' or 'step'; None = default (FW8)
        loss_type: str | None = None,  # unused since NET1b (the loss is always last-step CE); kept so configs still build
        quant: bool = False,
        use_optimizer: bool = True,
        optimizer=None,
        grad_clip: float | None = None,
    ):
        """
        Initialize BPTT trainer.
        
        Args:
            network: Neural network to train
            lr: Learning rate
            batch_size: Training batch size
            loss_type: Ignored (the spike-count loss path is gone; the loss is last-step CE)
            quant: Quantization flag (unused for BPTT, kept for interface compatibility)
            use_optimizer: Whether to use optimizer (always True for BPTT)
            optimizer: Pre-configured optimizer (if None, creates Adam)
            grad_clip: Max gradient norm for clipping (None disables clipping).
                       Standard values: 1.0 (aggressive) to 5.0 (conservative).
        """
        super().__init__()
        self._init_schedule(update_schedule)
        self.network = network
        self.lr = lr
        self.batch_size = batch_size
        
        # Store provided optimizer or mark for lazy creation after .to(device)
        self._external_optimizer = optimizer
        if optimizer is not None:
            self.optimizer = optimizer
        else:
            # Create optimizer - will be recreated in to() if device changes
            self.optimizer = torch.optim.Adam(network.parameters(), lr=lr)
        
        self.loss_type = loss_type
        self.grad_clip = grad_clip

    def train_sample(self, data: torch.Tensor, target: torch.Tensor):
        """
        Train on a single batch using BPTT.
        
        Uses gradient-based backpropagation through all timesteps with
        snnTorch's surrogate gradient functions.
        
        Args:
            data: Input tensor of shape [num_timesteps, batch_size, in_features]
            target: Target labels of shape [batch_size]
            
        Returns:
            loss: Scalar loss tensor
            pred: Predictions of shape [batch_size, 1]
        """
        num_timesteps = data.shape[0]
        
        # Enable gradients for BPTT
        with torch.enable_grad():
            # Reset network state
            self.network.reset()
            
            # Forward pass through all timesteps, recording the output membrane
            mem_rec = []
            
            for t in range(num_timesteps):
                spks, mems = self.network(data[t])
                mem_rec.append(mems[-1])  # Output layer membrane
            
            # Stack into tensors [num_steps, batch, classes]
            mem_out = torch.stack(mem_rec, dim=0)
            
            # Loss: cross-entropy on the head's membrane at the last step (Yin et al. 2021).
            loss = F.cross_entropy(mem_out[-1], target)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            if self.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip)
            self.optimizer.step()
            self._count_update()

        # Compute predictions (no gradients needed)
        with torch.no_grad():
            pred = predictions(self.network.logits()).unsqueeze(1)

        return loss.detach(), pred

    def reset(self):
        """Reset all LIF neuron states in the network."""
        self.network.reset()

    def to(self, device):
        """
        Move trainer and network to device, recreating optimizer with new parameters.
        
        This is necessary because optimizer holds references to parameter tensors.
        When network.to(device) is called, new tensors are created on the target device,
        but the optimizer still references the old CPU tensors.
        """
        # Move network to device (this creates new parameter tensors on target device)
        super().to(device)
        
        # Recreate optimizer with the new device parameters
        # (only if we created it ourselves, not if it was externally provided)
        if self._external_optimizer is None:
            self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.lr)
        
        return self
