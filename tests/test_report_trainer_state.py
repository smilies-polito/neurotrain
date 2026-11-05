"""Report for ticket 07 (spec 8_launch-fixes, D22): trainer state saved beside the best-epoch weights. CPU only.

Run with ``make test-trainer-state``.

Seam: ``experiment._train_and_evaluate`` on a tiny cell (TP on FC; DECOLLE on Conv; BPTT on FC), two
epochs where epoch 1 is made the best (``experiment.evaluate`` is wrapped: it returns a high
validation accuracy on the first call and a low one on the second, and records the trainer's S, G, H
at each call). The files it writes are read back with ``trainers.base_trainer.load_trainer_state``.
Then a fresh Python process rebuilds the network and a differently initialised trainer, loads the
weights and the state, and runs one fixed batch; the in-process reference gets the epoch-1 values
straight from the recorded copies, not from the file. Spies: TP's ``_spike`` (the target path),
DECOLLE's ``_local_readout``, and the ``.grad`` that reaches ``optimizer.step``.
"""

import logging
import subprocess
import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
_TESTS = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, C = 4, 4, 3
CELLS = {
    "tp": dict(
        trainer={"name": "tp", "lr": 1e-2},
        model={"name": "fc_snn", "in_shape": [12], "num_classes": C, "hidden_sizes": [8]},
    ),
    "decolle": dict(
        trainer={"name": "decolle", "lr": 1e-2},
        model={"name": "conv_snn", "in_shape": [1, 6, 6], "num_classes": C, "channels": [4],
               "kernel_sizes": [3], "pool_sizes": [2], "paddings": [1]},
    ),
    "bptt": dict(
        trainer={"name": "bptt", "lr": 1e-2},
        model={"name": "fc_snn", "in_shape": [12], "num_classes": C, "hidden_sizes": [8]},
    ),
}


def batch(kind):
    """The fixed batch used before and after the reload."""
    g = torch.Generator().manual_seed(5)
    shape = tuple(CELLS[kind]["model"]["in_shape"])
    return (torch.rand(T, B, *shape, generator=g) < 0.5).float(), torch.arange(B) % C


def build(kind, init_seed):
    """Fresh network and trainer; ``init_seed`` sets the random init (S, G, H come from it)."""
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    cfg = CELLS[kind]
    torch.manual_seed(init_seed)
    model = dict(cfg["model"])
    net = NETWORK_REGISTRY[model.pop("name")](**model)
    t = dict(cfg["trainer"])
    trainer = TRAINER_REGISTRY[t.pop("name")](network=net, lr=t.pop("lr"), batch_size=B, seed=0, **t)
    return net, trainer


def probe(kind, trainer):
    """One train_sample on the fixed batch: loss, the target path / local readouts, grads at step."""
    seen = {"path": [], "grads": []}
    if kind == "tp":
        real = trainer._spike

        def spy(v):
            out = real(v)
            seen["path"].append(out.detach().clone())
            return out

        trainer._spike = spy
    elif kind == "decolle":
        real = trainer._local_readout

        def spy(spk, idx):
            out = real(spk, idx)
            seen["path"].append(out.detach().clone())
            return out

        trainer._local_readout = spy
    real_step = trainer.optimizer.step

    def step(*a, **k):
        seen["grads"].append([p.grad.detach().clone() for g in trainer.optimizer.param_groups
                              for p in g["params"] if p.grad is not None])
        return real_step(*a, **k)

    trainer.optimizer.step = step
    trainer.reset()
    data, target = batch(kind)
    loss, _ = trainer.train_sample(data, target)
    return {"loss": float(loss), "path": seen["path"], "grads": seen["grads"]}


def flat(res):
    """Everything a probe returns, as a list of tensors."""
    return [torch.tensor(res["loss"])] + res["path"] + [g for step in res["grads"] for g in step]


_FRESH = """
import sys, torch
sys.path[:0] = [{src!r}, {tests!r}]
import test_report_trainer_state as M
from trainers.base_trainer import load_trainer_state
net, trainer = M.build({kind!r}, init_seed=999)
net.load_state_dict(torch.load({weights!r}, map_location="cpu"))
load_trainer_state(trainer, {weights!r})
torch.save(M.flat(M.probe({kind!r}, trainer)), {out!r})
"""


def _fresh_process(kind, weights, out):
    code = _FRESH.format(src=str(_ROOT / "src"), tests=str(_TESTS), kind=kind,
                         weights=str(weights), out=str(out))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=_ROOT)
    return torch.load(out)


def _loader_factory(kind):
    shape = tuple(CELLS[kind]["model"]["in_shape"])

    def loader(batch_size=B, T=T, **_ignored):
        def make():
            g = torch.Generator().manual_seed(0)
            return [((torch.rand(T, batch_size, *shape, generator=g) < 0.5).float(),
                     torch.arange(batch_size) % C) for _ in range(2)]
        return make(), make(), make()

    return loader


def _train(kind, tmp_path, monkeypatch):
    """Two epochs, epoch 1 best. Returns (metrics, out dir, state copies at the two evaluations, trainer)."""
    import experiment
    from campaign.experiment_spec import ExperimentSpec
    from datasets import LOADER_REGISTRY

    LOADER_REGISTRY["tiny_state"] = _loader_factory(kind)
    holder, copies, calls = {}, [], {"val": 0}
    real_train, real_eval = experiment.train_one_epoch, experiment.evaluate

    def train_spy(trainer, *a, **k):
        holder["trainer"] = trainer
        return real_train(trainer, *a, **k)

    def snapshot(trainer):
        if kind == "tp":
            return {"S": trainer.S.weight.detach().clone()}
        if kind == "decolle":
            return {"G": [g.detach().clone() for g in trainer.G],
                    "H": [h.detach().clone() for h in trainer.H]}
        return {}

    def eval_spy(network, loader, device, progress=False):
        out = dict(real_eval(network, loader, device, progress=progress))
        calls["val"] += 1
        if calls["val"] <= 2:  # the two validation passes (the third call is the test pass)
            copies.append(snapshot(holder["trainer"]))
            out["accuracy"] = 0.9 if calls["val"] == 1 else 0.1
        return out

    monkeypatch.setattr(experiment, "train_one_epoch", train_spy)
    monkeypatch.setattr(experiment, "evaluate", eval_spy)
    spec = ExperimentSpec(
        name="ts", opt=False, trainer=dict(CELLS[kind]["trainer"]), model=dict(CELLS[kind]["model"]),
        dataset={"name": "tiny_state", "T": T},
        runtime={"epochs": 2, "device": "cpu", "seed": 7, "batch_size": B, "neurobench": False},
    )
    out = tmp_path / kind
    out.mkdir()
    try:
        m = experiment._train_and_evaluate(spec, out, logging.getLogger("ts"))
    finally:
        LOADER_REGISTRY.pop("tiny_state", None)
    return m, out, copies, holder["trainer"]


def _same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


def test_trainer_state_report(tmp_path, monkeypatch):
    """TP's S and DECOLLE's G, H of the best epoch are saved beside best_weights.pt and reload in a
    fresh process to the same behaviour; BPTT writes nothing extra.
    Why it matters: the metrics pass later needs the trained system, and the 120 final runs cannot be redone for it."""
    from trainers.base_trainer import load_trainer_state

    seed(0)
    asked = "make test-trainer-state\npytest tests/test_report_trainer_state.py -s"
    notes, checks, results = [], {}, {}
    for kind in ("tp", "decolle", "bptt"):
        m, out, copies, trainer = _train(kind, tmp_path, monkeypatch)
        results[kind] = (m, out, copies, trainer)
        notes.append(f"{kind}: best_epoch {m['best_epoch']}; files {sorted(p.name for p in out.iterdir())}")
        assert m["best_epoch"] == 1

    # TP S from the file
    m, out, copies, trainer = results["tp"]
    _, fresh = build("tp", 123)
    load_trainer_state(fresh, m["best_weights_path"])
    s_file = fresh.S.weight.detach()
    checks["TP S from the file -> equals S at epoch 1, not at the last epoch"] = (
        torch.equal(s_file, copies[0]["S"]) and not torch.equal(copies[0]["S"], copies[1]["S"])
        and not torch.equal(s_file, trainer.S.weight.detach())
    )

    # DECOLLE G and H
    md, _outd, copiesd, trd = results["decolle"]
    _, fd = build("decolle", 123)
    load_trainer_state(fd, md["best_weights_path"])
    checks["DECOLLE G and H from the file -> equal the trainer's"] = (
        _same([g.detach() for g in fd.G], copiesd[0]["G"])
        and _same([h.detach() for h in fd.H], copiesd[0]["H"])
        and _same(copiesd[0]["G"], [g.detach() for g in trd.G])
        and _same(copiesd[0]["H"], [h.detach() for h in trd.H])
    )

    # Fresh-process reload, same batch
    same = {}
    for kind in ("tp", "decolle"):
        m, out, copies, _ = results[kind]
        net, ref = build(kind, 999)
        net.load_state_dict(torch.load(m["best_weights_path"], map_location="cpu"))
        if kind == "tp":
            ref.S.weight.data.copy_(copies[0]["S"])
        else:
            for p, c in zip(ref.G, copies[0]["G"]):
                p.data.copy_(c)
            for p, c in zip(ref.H, copies[0]["H"]):
                p.data.copy_(c)
        expect = flat(probe(kind, ref))
        got = _fresh_process(kind, m["best_weights_path"], tmp_path / f"{kind}_fresh.pt")
        same[kind] = _same(expect, got) and len(expect) > 3
    checks["reload in a fresh process, same batch -> same TP target trajectory, loss and gradients; "
           "same DECOLLE local readouts"] = same["tp"] and same["decolle"]

    # Network predictions unchanged
    net_ok = True
    for kind in ("tp", "decolle"):
        m, *_ = results[kind]
        net, trainer = build(kind, 5)
        net.load_state_dict(torch.load(m["best_weights_path"], map_location="cpu"))
        data, _t = batch(kind)

        def preds():
            net.reset()
            for t in range(T):
                net(data[t])
            return net.logits().detach().clone()

        before = preds()
        load_trainer_state(trainer, m["best_weights_path"])
        net_ok &= torch.equal(before, preds())
    checks["network validation predictions after reload -> unchanged"] = net_ok

    # BPTT
    mb, outb, _, trb = results["bptt"]
    checks["BPTT run -> no extra file, weights file as before"] = (
        sorted(p.name for p in outb.iterdir() if p.suffix == ".pt") == ["best_weights.pt"]
        and set(torch.load(mb["best_weights_path"])) == set(trb.network.state_dict())
    )
    checks["weights file of TP and DECOLLE -> still the network state dict only"] = all(
        set(torch.load(results[k][0]["best_weights_path"])) == set(results[k][3].network.state_dict())
        for k in ("tp", "decolle")
    )
    show("trainer state beside the weights", asked, {"numbers": notes}, checks)
