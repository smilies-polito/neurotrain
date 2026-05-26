"""
BPTT trainer with fake weight quantization.

Extends BPTTTrainer to simulate hardware weight-precision constraints:
after each training step, all learnable weight tensors (p.data) are clamped
to a uniform n-bit grid.  Activations and gradients are left in full precision
— this is a weight-storage proxy, not full quantized arithmetic.

When weight_quant_bits is None (or absent from the config), the trainer
behaves identically to BPTTTrainer with zero overhead.
"""

from __future__ import annotations

import torch

from trainers.bptt_trainer import BPTTTrainer


def fake_quantize_weights(tensor: torch.Tensor, n_bits: int) -> torch.Tensor:
    """
    Clamp tensor values to a symmetric n-bit uniform grid.

    Uses per-tensor absolute-max scaling so the quantization range adapts
    to the current weight magnitude.  No gradient graph is involved.

    Args:
        tensor:  Weight tensor to quantize (any shape).
        n_bits:  Number of bits, including the sign bit (e.g. 4 → range [-8, 7]).

    Returns:
        Quantized tensor cast back to tensor.dtype.
    """
    qmax = 2 ** (n_bits - 1) - 1
    scale = tensor.detach().abs().max().clamp(min=1e-8) / qmax
    quantized = (tensor.detach() / scale).clamp(-(qmax + 1), qmax).round() * scale
    return quantized.to(tensor.dtype)


class BPTTQuantTrainer(BPTTTrainer):
    """
    BPTT trainer with fake weight quantization applied after each parameter update.

    Identical to BPTTTrainer except that every time train_sample() completes
    the optimizer step, each weight tensor is snapped to the nearest value on a
    weight_quant_bits-bit uniform grid.  Set weight_quant_bits=None to disable.
    """

    def __init__(
        self,
        network,
        lr: float,
        batch_size: int,
        weight_quant_bits: int | None = None,
        **kwargs,
    ):
        # Pop weight_quant_bits before forwarding to BPTTTrainer so it is
        # stored on this instance rather than consumed silently by **kwargs.
        super().__init__(network, lr, batch_size, **kwargs)
        self.weight_quant_bits = weight_quant_bits

    def train_sample(self, data: torch.Tensor, target: torch.Tensor):
        """
        Run one BPTT training step, then quantize all learnable weights.

        The super() call runs the full BPTT algorithm unchanged: forward pass
        across all timesteps, surrogate-gradient backward, optimizer.step().
        Quantization is applied to p.data after super() returns, i.e. after
        optimizer.step() has completed and the enable_grad context has exited.

        Args:
            data:   [T, B, ...] input tensor
            target: [B] target labels

        Returns:
            (loss, pred) — identical to BPTTTrainer.train_sample()
        """
        result = super().train_sample(data, target)

        if self.weight_quant_bits is not None:
            for p in self.network.parameters():
                if p.requires_grad:
                    with torch.no_grad():
                        p.data = fake_quantize_weights(p.data, self.weight_quant_bits)

        return result
