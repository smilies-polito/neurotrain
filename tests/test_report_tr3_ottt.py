"""Report for TR3: OTTT's trace decay is the network's beta, its synapse gradient is OTTT's formula on
every layer (the first one included), and a NaN gradient raises instead of being zeroed.
CPU only, a few seconds.

Run with ``make test-tr3-ottt``.

Seam: ``TRAINER_REGISTRY["ottt"]`` on a tiny FC and a tiny RC, synthetic spike input. The gradient the
trainer hands to the optimizer is captured by an lr = 0 optimizer and compared with a formula computed
here from plain autograd: for every nn.Linear, dW = sum_t (dL_t/dI_t)^T a_hat[t], with
a_hat[t] = beta * a_hat[t-1] + (input spikes at t) and I_t the synapse output.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from show import seed, show

T, B, IN, HID, C = 6, 5, 12, [10], 3
BETA = 0.8


def _net(kind: str):
    from networks import NETWORK_REGISTRY

    name = {"FC": "fc_snn", "RC": "r_snn"}[kind]
    torch.manual_seed(3)
    net = NETWORK_REGISTRY[name](in_shape=(IN,), num_classes=C, hidden_sizes=HID, beta=BETA)
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(3.0)  # enough drive for the hidden layer to spike
    return net


def _data():
    g = torch.Generator().manual_seed(5)
    return (torch.rand(T, B, IN, generator=g) < 0.5).float(), torch.randint(0, C, (B,), generator=g)


class _GradSpy(torch.optim.SGD):
    """lr = 0: weights never move; step() keeps the gradients the trainer produced."""

    def __init__(self, params):
        super().__init__(params, lr=0.0)
        self.seen = None

    def step(self, closure=None):
        self.seen = [None if p.grad is None else p.grad.detach().clone() for g in self.param_groups for p in g["params"]]
        return super().step(closure)


def _detach_state(net):
    for m in net.modules():
        for k, v in vars(m).items():
            if isinstance(v, torch.Tensor):
                setattr(m, k, v.detach())
        for k, b in m._buffers.items():
            if b is not None:
                m._buffers[k] = b.detach()


def _trainer(net, optimizer=None):
    from trainers import TRAINER_REGISTRY

    return TRAINER_REGISTRY["ottt"](network=net, lr=0.0, batch_size=B, optimizer=optimizer)


def _trainer_grads(net, data, target):
    spy = _GradSpy(net.parameters())
    _trainer(net, spy).train_sample(data, target)
    return spy.seen


def _formula_grads(net, data, target):
    """OTTT's gradient from plain autograd and explicit presynaptic traces."""
    linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
    outs, ins = {m: [] for m in linears}, {m: [] for m in linears}

    def hook(m, i, o):
        o.retain_grad()
        outs[m].append(o)
        ins[m].append(i[0].detach())

    hs = [m.register_forward_hook(hook) for m in linears]
    net.reset()
    gouts = {m: [] for m in linears}
    for t in range(T):
        _detach_state(net)
        for m in linears:
            outs[m].clear()
            ins[m].clear()
        _, mem_rec = net(data[t])
        F.cross_entropy(mem_rec[-1], target).div(T).backward()
        for m in linears:
            for k, o in enumerate(outs[m]):
                gouts[m].append((o.grad.detach(), ins[m][k]))
    for h in hs:
        h.remove()
    grads = {}
    for m in linears:
        trace, dw, db = 0.0, torch.zeros_like(m.weight), None
        for g, pre in gouts[m]:
            trace = BETA * trace + pre
            dw += g.t() @ trace
            if m.bias is not None:
                db = g.sum(0) if db is None else db + g.sum(0)
        grads[m.weight] = dw
        if m.bias is not None:
            grads[m.bias] = db
    return [grads.get(p) for p in net.parameters()], linears


def _cosine(a, b):
    return float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def test_report_tr3_ottt():
    seed(0)
    data, target = _data()
    rows, decays, cos_first, max_err = [], {}, {}, {}
    for kind in ("FC", "RC"):
        net = _net(kind)
        decays[kind] = _trainer(net).trace_decay
        theirs = _trainer_grads(_net(kind), data, target)
        ref_net = _net(kind)
        ref, linears = _formula_grads(ref_net, data, target)
        first = linears[0].weight
        names = [n for n, _ in ref_net.named_parameters()]
        first_idx = [i for i, p in enumerate(ref_net.parameters()) if p is first][0]
        cos_first[kind] = _cosine(theirs[first_idx], ref[first_idx])
        max_err[kind] = max(float((a - b).abs().max()) for a, b in zip(theirs, ref) if b is not None)
        rows.append(f"{kind}  params {names}")
        rows.append(f"{kind}  cosine(first synapse, formula) {cos_first[kind]:.6f}  max |diff| {max_err[kind]:.2e}")

    # NaN injected into one gradient: must raise, weights must not move.
    net = _net("FC")
    w0 = [p.detach().clone() for p in net.parameters()]
    list(net.parameters())[0].register_hook(lambda g: g * float("nan"))
    try:
        _trainer(net).train_sample(data, target)
        raised = False
    except FloatingPointError as e:
        raised, msg = True, str(e)
    unmoved = all(torch.equal(a, b) for a, b in zip(w0, net.parameters()))

    # A network that does not expose beta: no silent default decay.
    class NoBeta(nn.Module):
        n_classes = C

        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(IN, C)

    try:
        _trainer(NoBeta())
        no_beta_raises = False
    except (AttributeError, ValueError, TypeError):
        no_beta_raises = True

    show(
        "tr3 ottt",
        f"make test-tr3-ottt\ntiny FC and RC, in {IN}, hidden {HID}, {C} classes, beta {BETA}, "
        f"synthetic spikes [T={T}, B={B}, {IN}], CPU",
        {
            "in": [f"network beta  {BETA}", f"loss  cross-entropy of the head membrane at every step, / T"],
            "through": [f"trace decay  FC {decays['FC']}  RC {decays['RC']}", *rows],
            "out": [f"NaN gradient -> {'FloatingPointError' if raised else 'no error'}; weights unchanged {unmoved}"],
        },
        {
            "trace decay -> equals beta (FC and RC)": decays["FC"] == BETA and decays["RC"] == BETA,
            "gradient vs OTTT's formula, first layer included -> match (FC and RC)": all(
                cos_first[k] > 0.99999 and max_err[k] < 1e-5 for k in cos_first
            ),
            "injected NaN in a gradient -> raises, not zeroed, no step taken": raised and unmoved,
            "network without beta -> no silent default decay": no_beta_raises,
        },
    )
