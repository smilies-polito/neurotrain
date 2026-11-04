"""Report for NET1a: every FC, RC and Conv network can end in an integrator head and exposes
``logits()``; the shared ``evaluate()`` predicts from ``logits()`` only. CPU only, seconds.

Run with ``make test-net1-logits``.

Seams: the network built from the registry (forward over T steps, then ``logits()``), and
``campaign.training_loop.evaluate`` on a one-batch loader. The tie case calls ``logits()`` directly.
"""

import sys
from pathlib import Path

import torch

from show import layer_table, seed, show, sparkline

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, C = 8, 6, 4
KINDS = {
    "fc_snn": dict(in_shape=(20,), num_classes=C, hidden_sizes=[16]),
    "r_snn": dict(in_shape=(20,), num_classes=C, hidden_sizes=[16]),
    "conv_snn": dict(in_shape=(1, 20, 20), num_classes=C),
}


def _build(kind: str, **kw):
    from networks import NETWORK_REGISTRY

    return NETWORK_REGISTRY[kind](**KINDS[kind], **kw)


def _input(kind: str):
    shape = KINDS[kind]["in_shape"]
    return (torch.rand(T, B, *shape) < 0.5).float()


def _run(net, x):
    """Forward over T steps; returns the output spikes and the head's output currents, both [T, B, C]."""
    net.reset()
    out_spikes, head_in = [], []
    head = net.fc_out if hasattr(net, "fc_out") else net.fc if hasattr(net, "fc") else net.synapses[-1]
    hook = head.register_forward_hook(lambda m, i, o: head_in.append(o.detach().clone()))
    for t in range(x.size(0)):
        spk_rec, _ = net(x[t])
        out_spikes.append(spk_rec[-1].detach())
    hook.remove()
    return torch.stack(out_spikes), torch.stack(head_in)


def test_net1_logits_report():
    """Integrator head: logits() is the running sum of the output currents, never spikes; a silent
    network is not rewarded by argmax ties; evaluate() reads logits() for both head kinds.
    Why it matters: every trainer must be scored on the readout it was trained for.
    """
    from campaign.training_loop import evaluate

    seed(0)
    asked = (
        "make test-net1-logits\npytest tests/test_report_net1_logits.py -s\n"
        f"networks: fc_snn, r_snn, conv_snn; out_integrator=True, out_beta=1.0; T={T}, batch={B}, classes={C}"
    )
    through, out, numbers, checks = [], [], [], {}
    shape_ok, sum_ok, nospike_ok = {}, {}, {}
    sample_x = None
    for kind in KINDS:
        net = _build(kind, out_integrator=True, out_beta=1.0)
        x = _input(kind)
        spikes, currents = _run(net, x)
        lg = net.logits()
        shape_ok[kind] = tuple(lg.shape) == (B, C)
        sum_ok[kind] = torch.allclose(lg, currents.sum(0), atol=1e-5)
        nospike_ok[kind] = float(spikes.abs().sum()) == 0.0
        if sample_x is None:
            sample_x = (net, x)
        through.append(f"{kind:9s} logits shape  {list(lg.shape)}")
        out.append(f"{kind:9s} sample 0 logits  {[round(v, 3) for v in lg[0].tolist()]}")
        out.append(f"{kind:9s} sample 0 sum of currents  {[round(v, 3) for v in currents.sum(0)[0].tolist()]}")
        numbers.append(f"{kind:9s} output spikes over T  {int(spikes.sum())}")
        numbers.append(f"{kind:9s} max |logits - sum of currents|  {float((lg - currents.sum(0)).abs().max()):.2e}")
    net0, x0 = sample_x
    through.append(layer_table(net0, x0[0]))
    in_ = [f"[time, batch, features]  {list(x0.shape)}", "sample 0 input rate  " + sparkline(x0[:, 0].mean(1).tolist())]

    # tie: a network that never spikes (zero input), labels all class 0
    sil = _build("fc_snn")  # old spiking head
    zeros = torch.zeros(T, B, 20)
    sil.reset()
    for t in range(T):
        sil(zeros[t])
    tie_logits = sil.logits()
    all_zero = bool((tie_logits == 0).all())
    loader = [(zeros, torch.zeros(B, dtype=torch.long))]
    acc_silent = evaluate(sil, loader, torch.device("cpu"))["accuracy"]
    numbers.append(f"silent network: logits all zero {all_zero}; accuracy on all-class-0 batch  {acc_silent}")

    # evaluate() reads logits(): force logits to class 2 and compare
    pred_ok = {}
    for label, kw in (("spiking head", {}), ("integrator head", dict(out_integrator=True))):
        net = _build("fc_snn", **kw)
        calls = []
        fixed = torch.zeros(B, C)
        fixed[:, 2] = 1.0
        net.logits = lambda: (calls.append(1), fixed)[1]
        tgt = torch.tensor([2, 2, 2, 0, 1, 3])
        acc = evaluate(net, [(_input("fc_snn"), tgt)], torch.device("cpu"))["accuracy"]
        pred_ok[label] = bool(calls) and abs(acc - 3 / 6) < 1e-9
        numbers.append(f"{label}: logits() called {len(calls)}x; accuracy with logits forced to class 2  {acc:.3f} (expect 0.500)")

    checks["logits() shape on FC, RC, Conv -> [batch, n_classes]"] = all(shape_ok.values())
    checks["out_beta = 1, head membrane vs sum of output currents over T -> equal"] = all(sum_ok.values())
    checks["output spikes over T -> none"] = all(nospike_ok.values())
    checks["network that never spikes, batch where argmax(0) would be right -> accuracy 0 (tie counts as wrong)"] = (
        all_zero and acc_silent == 0.0
    )
    checks["evaluate() on a spiking-head and an integrator-head network -> both predict from logits()"] = all(
        pred_ok.values()
    )
    show("net1 logits", asked, {"in": in_, "through": through, "out": out, "numbers": numbers}, checks)
