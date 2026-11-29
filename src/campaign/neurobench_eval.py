"""
Inference metrics of a trained network with NeuroBench (R2.6), on the test set.

NeuroBench is used as shipped, with four adaptations to NeuroTrain's networks and loaders (issue EV3):
  1. batch-first input: our loaders are time-major ``[T, B, ...]`` and NeuroBench reads
     ``data[0].size(0)`` as the batch size, so it gets a view that yields ``data.transpose(0, 1)``.
  2. predictions from the readout membrane: the integrator readout never spikes, so the model returns
     ``predictions(network.logits())``, the same rule ``evaluate()`` uses.
  3. hidden layers only: the integrator readout (threshold 1e9) is not an activation layer.
  4. each layer once: NeuroBench finds layers through ``children()``, and our networks register each
     layer under two attributes, so without this every layer is hooked twice and the ACs and MACs double.

``effective_acs`` counts accumulates triggered by spikes (binary inputs); ``effective_macs`` counts the
multiply-accumulates of layers with analog input (the first layer on SHD or direct-coded images), nonzero
inputs only; ``dense_ops`` counts every operation of a dense input. All per sample.
"""

from __future__ import annotations

import torch
from neurobench.benchmarks import Benchmark
from neurobench.metrics.static import Footprint, ParameterCount
from neurobench.metrics.workload import (
    ActivationSparsity,
    ActivationSparsityByLayer,
    ClassificationAccuracy,
    SynapticOperations,
)
from neurobench.models import SNNTorchModel

READOUT_THRESHOLD = 1e8  # the integrator heads use threshold 1e9 and never fire


@torch.no_grad()
def run_neurobench(network: torch.nn.Module, test_loader, device) -> dict:
    """NeuroBench's inference metrics of ``network`` (eval mode, current weights) on ``test_loader``."""
    network.eval()
    model = HiddenLayersModel(network)
    benchmark = Benchmark(
        model, BatchFirst(test_loader), [], [],
        [[Footprint, ParameterCount],
         [ClassificationAccuracy, ActivationSparsity, ActivationSparsityByLayer, SynapticOperations]],
    )
    results = benchmark.run(device=device, quiet=True)
    benchmark.workload_metric_manager.cleanup_hooks(model)  # otherwise they stay on the network
    synops = results["SynapticOperations"]
    return {
        "spike_rate": 1.0 - results["ActivationSparsity"],
        "spike_rate_per_layer": {name: 1.0 - s for name, s in results["ActivationSparsityByLayer"].items()},
        "effective_acs": synops["Effective_ACs"],
        "effective_macs": synops["Effective_MACs"],
        "dense_ops": synops["Dense"],
        "parameter_count": results["ParameterCount"],
        "footprint_bytes": results["Footprint"],
        "neurobench_accuracy": results["ClassificationAccuracy"],  # cross-check: equals test_accuracy
    }


class HiddenLayersModel(SNNTorchModel):
    """NeuroBench's snnTorch model with our step loop, logits readout and no readout activation layer."""

    def __call__(self, data):  # data: [B, T, ...]
        self.net.reset()
        for t in range(data.size(1)):
            self.net(data[:, t])
        return self.net.predictions(self.net.logits())

    def activation_layers(self):
        return _unique([layer for layer in super().activation_layers()
                        if float(layer["layer"].threshold) < READOUT_THRESHOLD], lambda layer: layer["layer"])

    def connection_layers(self):
        return _unique(super().connection_layers(), lambda layer: layer)


def _unique(layers, module_of):
    """NeuroBench walks children(), so a layer our networks register under two attributes is found twice."""
    seen, kept = set(), []
    for layer in layers:
        if id(module_of(layer)) not in seen:
            seen.add(id(module_of(layer)))
            kept.append(layer)
    return kept


class BatchFirst:
    """The test loader as NeuroBench expects it: ``[B, T, ...]`` batches; ``len(dataset)`` counts the samples."""

    def __init__(self, loader):
        self.loader = loader
        self.dataset = range(len(loader.dataset))

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for data, target in self.loader:
            yield data.transpose(0, 1), target
