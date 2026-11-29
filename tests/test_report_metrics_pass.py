"""Report for the final measurement pass (R2.6, R1.4): training metrics by NeuroTrain, inference metrics by
NeuroBench, on the selected network of every final run. CPU, synthetic spikes, about 20 s.

Run with ``make test-metrics-pass``.

Seam: ``campaign.metrics_pass`` and ``campaign.neurobench_eval`` on tiny FC, RC and Conv networks with a
real time-major DataLoader, and ``experiment._train_and_evaluate`` with a synthetic dataset registered.
NeuroBench's numbers are compared with our own forward hooks on the same weights.
"""

import copy
import logging

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from show import seed, show

C = 4
READOUT = 1e8


def _loader(n, T, shape, batch=8):
    from datasets.rate import time_major_collate

    g = torch.Generator().manual_seed(0)
    x = (torch.rand(n, T, *shape, generator=g) < 0.3).float()
    y = torch.randint(0, C, (n,), generator=g)
    return DataLoader(TensorDataset(x, y), batch_size=batch, collate_fn=time_major_collate)


def _network(name):
    from networks import NETWORK_REGISTRY

    args = {"fc_snn": dict(in_shape=(20,), hidden_sizes=[16, 12]),
            "r_snn": dict(in_shape=(20,), hidden_sizes=[16]),
            "conv_snn": dict(in_shape=(2, 16, 16), preset="small")}[name]
    net = NETWORK_REGISTRY[name](num_classes=C, **args)
    with torch.no_grad():  # random tiny networks are nearly silent; scale so the hidden layers spike
        for p in net.parameters():
            p.mul_(3.0)
    return net


@torch.no_grad()
def _hooks(net, loader):
    """Our own count: hidden spike rate and accumulates per sample (binary inputs), each module once."""
    import snntorch

    spikes, steps, acs, n = [0.0], [0], [0.0], 0
    handles = []
    for m in {id(m): m for m in net.modules()}.values():
        if isinstance(m, snntorch.SpikingNeuron) and float(m.threshold) < READOUT:
            def h(mod, i, o):
                spikes[0] += float(o[0].sum())
                steps[0] += o[0].numel()
            handles.append(m.register_forward_hook(h))
        elif isinstance(m, (nn.Linear, nn.Conv2d)):
            def s(mod, i, o):
                x = i[0]
                dense = (mod.in_features * mod.out_features if isinstance(mod, nn.Linear) else
                         o.shape[-2] * o.shape[-1] * mod.out_channels * mod.in_channels * mod.kernel_size[0]
                         * mod.kernel_size[1] // mod.groups)
                acs[0] += dense * float((x != 0).float().sum()) / x[0].numel()
            handles.append(m.register_forward_hook(s))
    net.eval()
    for data, target in loader:
        net.reset()
        for t in range(data.size(0)):
            net(data[t])
        n += target.size(0)
    for h in handles:
        h.remove()
    return spikes[0] / steps[0], acs[0] / n


def _state(trainer_name, net_name, T):
    from campaign.metrics_pass import learning_state
    from trainers import TRAINER_REGISTRY

    net = _network(net_name)
    trainer = TRAINER_REGISTRY[trainer_name](network=net, lr=1e-3, batch_size=8)
    shape = (2, 16, 16) if net_name == "conv_snn" else (20,)
    return learning_state(net, trainer, _loader(16, T, shape), torch.device("cpu"))["learning_state_floats_per_sample"]


def test_metrics_pass_report(monkeypatch, tmp_path):
    import experiment
    from campaign.experiment_spec import ExperimentSpec
    from campaign.metrics_pass import epoch_summary, run_metrics_pass
    from campaign.neurobench_eval import run_neurobench
    from campaign.training_loop import evaluate
    from datasets import LOADER_REGISTRY
    from trainers import TRAINER_REGISTRY

    seed(0)
    asked = "make test-metrics-pass\npytest tests/test_report_metrics_pass.py -s"
    checks, numbers = {}, []
    cpu = torch.device("cpu")

    # 1. NeuroBench inference metrics against our hooks, on FC, RC and Conv.
    for name, shape in (("fc_snn", (20,)), ("r_snn", (20,)), ("conv_snn", (2, 16, 16))):
        net, loader = _network(name), _loader(24, 6, shape)
        nb = run_neurobench(net, loader, cpu)
        rate, acs = _hooks(net, loader)
        acc = evaluate(net, loader, cpu)["accuracy"]
        numbers.append(f"{name}: NeuroBench rate {nb['spike_rate']:.4f} / hooks {rate:.4f}, ACs {nb['effective_acs']:.1f} "
                       f"/ hooks {acs:.1f}, accuracy {nb['neurobench_accuracy']:.4f} / evaluate {acc:.4f}, "
                       f"layers {list(nb['spike_rate_per_layer'])}")
        checks[f"{name}: NeuroBench accuracy == evaluate() accuracy (logits readout, batch-first view)"] = \
            abs(nb["neurobench_accuracy"] - acc) < 1e-9
        checks[f"{name}: hidden spike rate == our hooks, readout excluded"] = abs(nb["spike_rate"] - rate) < 1e-6 \
            and 0 < rate < 1
        if name == "conv_snn":  # the hook scales dense MACs by the nonzero fraction; NeuroBench counts each
            # kernel position, so zero-padded borders differ slightly (2-10% on the paper's networks)
            checks[f"{name}: effective ACs per sample within 10% of our hooks (padding counted exactly)"] = \
                abs(nb["effective_acs"] - acs) <= 0.1 * acs
        else:
            checks[f"{name}: effective ACs per sample == our hooks (each layer counted once)"] = \
                abs(nb["effective_acs"] - acs) <= 1e-6 * max(acs, 1)
        checks[f"{name}: parameter count == the network's"] = \
            nb["parameter_count"] == sum(p.numel() for p in net.parameters())

    # 2. Learning state: BPTT keeps the history (grows with T), OTTT and E-prop do not.
    slopes = {}
    for trainer_name, net_name in (("bptt", "fc_snn"), ("ottt", "fc_snn"), ("eprop", "r_snn"), ("bptt", "conv_snn")):
        a, b = _state(trainer_name, net_name, 6), _state(trainer_name, net_name, 12)
        slopes[(trainer_name, net_name)] = b / a
        numbers.append(f"{trainer_name} on {net_name}: learning state {a:.0f} (T = 6), {b:.0f} (T = 12) floats per sample")
    checks["BPTT: learning state doubles when T doubles (FC and Conv, ratio 1.7 to 2.3)"] = all(
        1.7 < slopes[("bptt", n)] < 2.3 for n in ("fc_snn", "conv_snn"))
    checks["OTTT and E-prop: learning state independent of T (ratio 0.9 to 1.1)"] = all(
        0.9 < slopes[k] < 1.1 for k in (("ottt", "fc_snn"), ("eprop", "r_snn")))

    # 3. Epoch summary.
    ep = [{"epoch": e, "val_accuracy": v, "train_time_s": 2.0 * e, "train_peak_memory_mb": m}
          for e, v, m in ((1, 0.5, 10.0), (2, 0.86, 12.0), (3, 0.9, 11.0))]
    summary = epoch_summary(ep)
    checks["epochs_to_95: first epoch >= 0.95 x best (0.86 >= 0.855 -> 2); time mean 4.0; peak max 12.0"] = \
        summary == {"epochs_to_95": 2, "time_per_epoch_s": 4.0, "peak_memory_mb": 12.0}

    # 4. The pass never changes the weights, also after real training (TP keeps graph-holding neuron buffers).
    net = _network("fc_snn")
    trainer = TRAINER_REGISTRY["bptt"](network=net, lr=1e-3, batch_size=8)
    before = copy.deepcopy(net.state_dict())
    block = run_metrics_pass(net, trainer, _loader(16, 6, (20,)), _loader(16, 6, (20,)), cpu, ep)
    checks["the pass leaves every weight unchanged"] = all(torch.equal(before[k], v) for k, v in net.state_dict().items())
    tp_net = _network("r_snn")
    tp = TRAINER_REGISTRY["tp"](network=tp_net, lr=1e-3, batch_size=8)
    x, y = next(iter(_loader(16, 6, (20,))))
    tp.reset()
    tp.train_sample(x, y)  # leaves non-leaf buffers in TP's target neurons, as at the end of a real run
    tp_block = run_metrics_pass(tp_net, tp, _loader(16, 6, (20,)), _loader(16, 6, (20,)), cpu, ep)
    checks["TP after a training step: the pass runs (graph-holding buffers detached before the copy)"] = \
        tp_block["training"]["learning_state_floats_per_sample"] is not None
    checks["block has training (epochs_to_95, time_per_epoch_s, peak_memory_mb, learning state, device) and inference"] = (
        set(block) == {"training", "inference"}
        and {"epochs_to_95", "time_per_epoch_s", "peak_memory_mb", "learning_state_floats_per_sample",
             "inference_state_floats_per_sample", "device"} <= set(block["training"])
        and block["training"]["device"] == "cpu")

    # 5. Through experiment.py: a final run has the block and the machine; an HPO trial has no block.
    monkeypatch.setitem(LOADER_REGISTRY, "synthetic_dl",
                        lambda batch_size, T, **kw: tuple(_loader(16, T, (20,), batch_size) for _ in range(3)))
    spec = ExperimentSpec(name="m", opt=False, trainer={"name": "bptt", "lr": 1e-3},
                          model={"name": "fc_snn", "in_shape": (20,), "num_classes": C, "hidden_sizes": [16]},
                          dataset={"name": "synthetic_dl", "T": 6},
                          runtime={"epochs": 2, "device": "cpu", "seed": 0, "batch_size": 8})
    out = tmp_path / "run"
    out.mkdir()
    m = experiment._train_and_evaluate(spec, out, logging.getLogger("metrics"))
    numbers.append(f"final run: metrics.training = {m['metrics']['training']}")
    checks["final run: metrics block present (pass on by default), NeuroBench accuracy == test_accuracy"] = (
        "error" not in m["metrics"] and abs(m["metrics"]["inference"]["neurobench_accuracy"] - m["test_accuracy"]) < 1e-9)
    checks["final run: machine records hostname and device"] = set(m["machine"]) == {"hostname", "device"}
    from helpers import FakeTrial
    trial_out = tmp_path / "trial"
    trial_out.mkdir()
    t = experiment._train_and_evaluate(spec, trial_out, logging.getLogger("metrics"), trial=FakeTrial())
    checks["HPO trial: no measurement pass (metrics is None)"] = t["metrics"] is None
    off = experiment._train_and_evaluate(
        ExperimentSpec(**{**spec.__dict__, "runtime": {**spec.runtime, "metrics": False}}), out, logging.getLogger("m"))
    checks["runtime.metrics: false -> no pass"] = off["metrics"] is None

    show("Final measurement pass", asked, {"numbers": numbers}, checks)
