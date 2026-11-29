"""
Final measurement pass (R2.6, R1.5, R1.4): one pass on the selected network at the end of every final run,
written to ``metrics.json`` under ``metrics`` as ``{"training": {...}, "inference": {...}}``.

It runs after the single test evaluation, on the best-validation weights, and never changes them or the
reported accuracy: the training part works on deep copies of network and trainer. HPO trials and pruned
runs have no pass.

Training (measured by NeuroTrain, NeuroBench has no training metrics):
  epochs_to_95                       first epoch whose validation accuracy is >= 95% of the run's best.
  time_per_epoch_s                   mean training time of an epoch (validation excluded).
  peak_memory_mb                     largest peak GPU memory of a training epoch (null on CPU).
  learning_state_floats_per_sample   values our implementation of the rule carries from one time step to the
                                     next, per sample, beyond what inference carries (parameters, gradients,
                                     input, targets and optimizer state are not counted). Measured with no
                                     per-trainer code by ``AllocationTracker`` on one training batch (after a
                                     warm-up batch), at batch B and B/2: values = shared + per_sample * B is solved,
                                     and the same count on an inference pass is subtracted. Null if the trainer
                                     never reads its input step by step.
  inference_state_floats_per_sample  the subtracted inference part (membranes, spikes).
  device                             GPU name, or "cpu".
Inference: NeuroBench on the test set (``campaign.neurobench_eval``).
"""

from __future__ import annotations

import copy
import statistics
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from campaign.neurobench_eval import run_neurobench


def run_metrics_pass(network, trainer, train_loader, test_loader, device, epoch_metrics) -> dict:
    """The ``metrics`` block of a final run: training and inference metrics of the selected network."""
    return {
        "training": {
            **epoch_summary(epoch_metrics),
            **learning_state(network, trainer, train_loader, device),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "inference": run_neurobench(network, test_loader, device),
    }


def epoch_summary(epoch_metrics: list[dict]) -> dict:
    """Epochs to 95% of the best validation accuracy, mean epoch time and peak training memory."""
    best = max(e["val_accuracy"] for e in epoch_metrics)
    peaks = [e["train_peak_memory_mb"] for e in epoch_metrics if e["train_peak_memory_mb"] is not None]
    return {
        "epochs_to_95": next(e["epoch"] for e in epoch_metrics if e["val_accuracy"] >= 0.95 * best),
        "time_per_epoch_s": statistics.fmean(e["train_time_s"] for e in epoch_metrics),
        "peak_memory_mb": max(peaks) if peaks else None,
    }


def learning_state(network, trainer, loader, device) -> dict:
    """Learning state per sample of one ``train_sample``, on copies of network and trainer."""
    _detach_buffers(network, trainer)
    network, trainer = copy.deepcopy((network, trainer))
    network.train()
    batches = iter(loader)
    warmup_data, warmup_target = (t.to(device) for t in next(batches))
    data, target = (t.to(device) for t in next(batches))
    batch_size = data.size(1)
    half = batch_size // 2
    if half < 1:
        raise ValueError("the learning-state fit needs a batch of at least 2 samples")

    _train_once(trainer, warmup_data, warmup_target)  # lazy state (traces, readout matrices) is built here
    full = _track_train_sample(trainer, data, target)
    halved = _track_train_sample(trainer, data[:, :half].contiguous(), target[:half].contiguous())
    per_sample = (full.worst_values - halved.worst_values) / (batch_size - half)
    inference = (_track_inference(network, data).worst_values
                 - _track_inference(network, data[:, :half].contiguous()).worst_values) / (batch_size - half)
    no_boundaries = full.n_steps == 0
    return {
        "learning_state_floats_per_sample": None if no_boundaries else per_sample - inference,
        "inference_state_floats_per_sample": inference,
    }


def _detach_buffers(*modules) -> None:
    """Drop the autograd graph that module buffers and tensor attributes may still hold from the last training
    step (TP's target-path neurons keep their last membrane and spikes; a network its last readout and membranes), so
    the modules can be deep-copied. Values are unchanged."""
    for module in modules:
        for m in module.modules():
            for name, buffer in m._buffers.items():
                if buffer is not None and not buffer.is_leaf:
                    m._buffers[name] = buffer.detach()
            for name, value in list(vars(m).items()):
                if torch.is_tensor(value) and not value.is_leaf:
                    setattr(m, name, value.detach())
                elif isinstance(value, (list, tuple)) and any(torch.is_tensor(v) and not v.is_leaf for v in value):
                    setattr(m, name, type(value)(v.detach() if torch.is_tensor(v) else v for v in value))


def _train_once(trainer, data, target):
    trainer.reset()
    trainer.train_sample(data, target)


def _track_train_sample(trainer, data, target) -> "AllocationTracker":
    trainer.reset()
    tracker = AllocationTracker(data)
    with tracker:
        trainer.train_sample(data, target)
    return tracker


@torch.no_grad()
def _track_inference(network, data) -> "AllocationTracker":
    """The same count on a plain forward pass: what the network itself carries from step to step."""
    network.reset()
    tracker = AllocationTracker(data)
    with tracker:
        for t in range(data.size(0)):
            network(data[t])
    network.reset()
    return tracker


class AllocationTracker(TorchDispatchMode):
    """Every value created during one train_sample: size, creation, last read, and the step boundaries.

    1. Every tensor operation is seen. An output whose storage is not shared with an input is a new value;
       every input is a read. A weakref on the storage records the free. Values are seen wherever they are
       held: locals, attributes, closures, network modules, autograd's saved graph.
    2. Streaming input: ``data[t]`` (select on dim 0 of the input batch, or of a same-size copy of it)
       returns a fresh copy, so step t's input stays alive only if the rule or autograd keeps it.
    3. A boundary is each fetch of a new step's input and the start of each backward pass. At a boundary,
       a value counts if it was created before it and is read after it. Max over boundaries.
    """

    def __init__(self, data):
        super().__init__()
        self.T = data.size(0)
        self.input_storages = {_storage_ptr(data)}  # the input batch and same-size copies of it
        self.input_numel = data.numel()
        self.live = {}      # storage ptr -> _Value
        self.values = []    # every _Value, alive or freed
        self.boundaries = []
        self.clock = 0
        self.n_steps = 0
        self.graph_task = -1  # autograd's current backward pass, -1 outside one

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        task = torch._C._current_graph_task_id()
        if task != -1 and task != self.graph_task:
            self.clock += 1
            self.boundaries.append(self.clock)  # a backward pass starts
        self.graph_task = task
        self.clock += 1
        inputs = [a for a in tree_leaves((args, kwargs)) if isinstance(a, torch.Tensor)]
        input_ptrs = {_storage_ptr(a) for a in inputs}
        for ptr in input_ptrs:
            if ptr in self.live:
                self.live[ptr].last_read = self.clock

        from_input = [a for a in inputs if _storage_ptr(a) in self.input_storages]
        if func is torch.ops.aten.select.int and from_input and args[0] is from_input[0] \
                and (args[1] if len(args) > 1 else 0) == 0 and args[0].size(0) == self.T:
            self.clock += 1
            self.boundaries.append(self.clock)  # the trainer fetches a new step's input
            self.n_steps += 1
            out = func(*args, **kwargs).clone()
            self._record(out)
            return out

        out = func(*args, **kwargs)
        for t in (x for x in tree_leaves(out) if isinstance(x, torch.Tensor)):
            ptr = _storage_ptr(t)
            if ptr in input_ptrs or ptr in self.live:
                continue  # a view, an in-place result, or an out= argument: not a new value
            if from_input and t.numel() == self.input_numel:
                self.input_storages.add(ptr)  # a copy of the whole input batch (e.g. a transpose made contiguous)
                continue
            self._record(t)
        return out

    def _record(self, tensor):
        storage = tensor.untyped_storage()
        if storage.nbytes() == 0:
            return
        value = _Value(storage.nbytes() // tensor.element_size(), self.clock)
        self.live[storage.data_ptr()] = value
        self.values.append(value)
        weakref.finalize(storage, self._free, storage.data_ptr(), value)

    def _free(self, ptr, value):
        if self.live.get(ptr) is value:
            del self.live[ptr]

    @property
    def worst_values(self) -> float:
        """Values carried across the worst boundary, by a sweep over creation and last-read events."""
        events = sorted([(v.created, v.n) for v in self.values] + [(v.last_read, -v.n) for v in self.values])
        best, best_total, total, i = None, -1, 0, 0
        for b in self.boundaries:
            while i < len(events) and events[i][0] < b:
                total += events[i][1]
                i += 1
            if total > best_total:
                best, best_total = b, total
        return 0.0 if best is None else float(sum(v.n for v in self.values if v.created < best < v.last_read))


class _Value:
    __slots__ = ("n", "created", "last_read")

    def __init__(self, n, created):
        self.n, self.created, self.last_read = n, created, created


def _storage_ptr(tensor) -> int:
    return tensor.untyped_storage().data_ptr()
