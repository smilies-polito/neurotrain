"""Report for the contract self-check (R1.5, R2.4): ``src/campaign/contract_check.py`` passes the shipped
components and names what a broken one gets wrong. CPU, no data, about 10 s.

Run with ``make test-contract-check``.

Seam: ``contract_check.main`` / ``check_trainer`` / ``check_model``, on the registries, with a few deliberately
broken components registered for the test only (their default YAML is supplied by patching ``load_default``).
"""

import torch

from show import show

# Registered without a default YAML, so no campaign can use them yet (a known gap, reported by the check).
NO_YAML = {"mackeyglass", "primatereaching", "speechcommands", "wisdm"}


def test_contract_check_report(monkeypatch, capsys):
    import campaign.contract_check as cc
    from datasets import LOADER_REGISTRY
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY, BaseTrainer
    from trainers.bptt_trainer import BPTTTrainer

    asked = "make test-contract-check\npython3 src/campaign/contract_check.py [--trainer N] [--model N] [--dataset N] [--load]"
    checks, numbers = {}, []

    # 1. Every shipped trainer and network meets the contract; every dataset with a default YAML does.
    status = cc.main([])
    out = capsys.readouterr().out
    fails = {line.split()[2] for line in out.splitlines() if line.startswith("FAIL")}
    numbers.append(out.strip().splitlines()[-1])
    checks["every registered trainer and network: PASS"] = not fails & (set(TRAINER_REGISTRY) | set(NETWORK_REGISTRY))
    checks[f"datasets: only the YAML-less NeuroBench loaders fail ({', '.join(sorted(NO_YAML))})"] = \
        fails == NO_YAML and status == 1
    checks["their reason: no default YAML"] = all(
        f"no default YAML config/default/datasets/{n}.yaml" in out for n in NO_YAML)

    # 2. Broken trainers: each names its own problem.
    class Sloppy(BaseTrainer):  # takes **kwargs and never counts its updates
        def __init__(self, network, lr, **kwargs):
            super().__init__()
            self.network = network

        def train_sample(self, data, target):
            return torch.tensor(0.0), torch.zeros(target.shape[0])

        def reset(self):
            pass

    class Lazy(BPTTTrainer):  # a full constructor, but train_sample neither counts nor learns
        def train_sample(self, data, target):
            return torch.tensor(float("nan")), torch.zeros(target.shape[0])

    real_default = cc.load_default
    monkeypatch.setattr(cc, "load_default", lambda kind, name: {"name": name, "supported_net_types": ["fc"]}
                        if name in ("sloppy", "lazy") else real_default(kind, name))
    monkeypatch.setitem(TRAINER_REGISTRY, "sloppy", Sloppy)
    monkeypatch.setitem(TRAINER_REGISTRY, "lazy", Lazy)
    sloppy, lazy = cc.check_trainer("sloppy"), cc.check_trainer("lazy")
    missing = cc.check_trainer("not_registered")
    numbers += [f"sloppy: {sloppy}", f"lazy: {lazy}", f"not_registered: {missing}"]
    checks["trainer with **kwargs -> named as non-strict"] = any("non-strict signature" in p for p in sloppy)
    checks["trainer whose train_sample returns NaN, counts nothing, learns nothing -> three problems on fc_snn"] = (
        any("not a finite scalar" in p for p in lazy) and any("update_count did not grow" in p for p in lazy)
        and any("no weight changed" in p for p in lazy) and all(p.startswith("on fc_snn") for p in lazy))
    checks["unregistered name -> 'not in TRAINER_REGISTRY'"] = "not in TRAINER_REGISTRY" in missing[0]

    # 3. Broken network: wrong readout shape.
    class WrongHead(NETWORK_REGISTRY["fc_snn"]):
        def forward(self, x):
            spk, mem = super().forward(x)
            return spk, [*mem[:-1], mem[-1][:, :1]]

    monkeypatch.setitem(NETWORK_REGISTRY, "fc_snn", WrongHead)
    wrong = cc.check_model("fc_snn")
    numbers.append(f"fc_snn with a 1-wide readout: {wrong}")
    checks["network whose readout is not [B, num_classes] -> named with both shapes"] = \
        any("readout membrane mems[-1] is (2, 1), expected (2, 10)" in p for p in wrong)

    # 4. A dataset loader without T.
    monkeypatch.setitem(LOADER_REGISTRY, "mnist", lambda batch_size, seed=None, pin_memory=False, num_workers=0,
                        data_root=None, download=True, direct_coding=False, augment=False: None)
    no_t = cc.check_dataset("mnist")
    numbers.append(f"mnist loader without T: {no_t}")
    checks["loader without T -> 'loader lacks the argument T' and the YAML key T is not an argument"] = (
        "loader lacks the argument 'T'" in no_t and any("key 'T' is not a constructor argument" in p for p in no_t))

    show("Contract self-check", asked, {"numbers": numbers}, checks)
