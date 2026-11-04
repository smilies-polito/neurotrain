"""
Base class for all SNN models in the framework.

Provides unified interface for evaluation, NeuroBench, and algorithm trainers.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple

import torch
import torch.nn as nn


def predictions(logits: torch.Tensor) -> torch.Tensor:
    """Predicted class per sample, [batch]. An exact tie for the maximum is -1 (always wrong), so a
    silent network is not rewarded by ``argmax`` picking class 0. Shared by evaluate() and the trainers."""
    top = logits.max(dim=1, keepdim=True).values
    unique = (logits == top).sum(dim=1) == 1
    return logits.argmax(dim=1).masked_fill(~unique, -1)


class BaseSNN(nn.Module, ABC):
    """
    Abstract base class for SNN models.

    All networks must implement forward(x), reset(), and n_classes.
    """
    net_tags: frozenset[str] = frozenset()

    def __init__(self) -> None:
        super().__init__()
        self._logits = None
        # Remember the output layer's membrane after every step; logits() returns the last one.
        self.register_forward_hook(self._remember_logits)

    @staticmethod
    def _remember_logits(module, inputs, output) -> None:
        module._logits = output[1][-1]

    def logits(self) -> torch.Tensor:
        """The output head's membrane at the final step, [batch, n_classes].

        With an integrator head (``out_integrator=True``, decay ``out_beta``) the head never fires, so
        this is the running sum of the output currents. Call it after the last forward step of a sample.
        """
        if self._logits is None:
            raise RuntimeError("logits() needs a forward pass first.")
        return self._logits

    predictions = staticmethod(predictions)  # same function as the module-level one

    @property
    def fully_connected(self) -> bool: return "fully_connected" in self.net_tags

    @property
    def convolutional(self) -> bool: return "convolutional" in self.net_tags

    @property
    def recurrent(self) -> bool: return "recurrent" in self.net_tags

    @property
    def single_layer(self) -> bool: return "single_layer" in self.net_tags

    @property
    def vgg(self) -> bool: return "vgg" in self.net_tags

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Single timestep forward pass.

        Args:
            x: Input tensor of shape [B, F].

        Returns:
            (spk_rec, mem_rec) where spk_rec[-1] has shape [B, n_classes].
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal state (membrane, spikes)."""
        pass

    @property
    @abstractmethod
    def n_classes(self) -> int:
        """Number of output classes."""
        pass
