"""Report for FW8a: every trainer takes an update-schedule setting and counts its optimizer steps.
CPU only, a few seconds.

Run with ``make test-update-schedule``.

Seam: ``experiment._train_and_evaluate`` (BPTT, synthetic loader, 2 epochs) and the saved
``metrics.json``; the trainer registry (built from the shared contract plus ``update_schedule``);
``campaign.config_check.check_spec`` for the build-time check. One batch is also pushed through
every registered trainer to show how many optimizer steps it takes today.
"""

import sys
from pathlib import Path

import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

N_BATCHES = 3  # the synthetic loader's default
EPOCHS = 2
T = 5

# Optimizer steps expected from ONE batch of T time steps, written down from the algorithms
# (not read back from the trainers). Since FW8b every trainer left on default steps once per batch.
EXPECTED_PER_BATCH = {
    "bptt": 1, "stsf": 1, "esd_rtrl": 1, "osttp": 1,
    "ostl": 1, "ottt": 1, "eprop": 1, "tp": 1, "decolle": 1, "tess": 1,
    "etlp": 1, "eprop_ff": 1, "eprop_conv": 1,
}


def _spec(dataset: str, trainer: dict | None = None, name: str = "sched_demo"):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name=name,
        opt=False,
        trainer=trainer or {"name": "bptt", "lr": 1e-3},
        model={"name": "fc_snn", "in_shape": [20], "num_classes": 4, "hidden_sizes": [8]},
        dataset={"name": dataset, "T": T},
        runtime={"epochs": EPOCHS, "device": "cpu", "seed": 7, "batch_size": 4, "neurobench": False},
    )


def _network_for(trainer: str):
    from networks import NETWORK_REGISTRY

    args = dict(in_shape=(20,), num_classes=4, hidden_sizes=[8])
    if trainer == "eprop":
        return NETWORK_REGISTRY["r_snn"](**args)
    if trainer == "tp":
        return NETWORK_REGISTRY["fc_snn"](**args)
    if trainer == "eprop_conv":
        return NETWORK_REGISTRY["conv_snn"](in_shape=(1, 4, 5), num_classes=4, channels=[4], kernel_sizes=[3],
                                            pool_sizes=[2], paddings=[1])
    return NETWORK_REGISTRY["fc_snn"](**args)


def _error_of(build) -> str | None:
    try:
        build()
    except Exception as e:  # noqa: BLE001 - the message is what is checked
        return f"{type(e).__name__}: {e}"
    return None


def test_update_schedule_report(synthetic_dataset, tmp_path):
    """BPTT counts 2N steps on `batch`; a nonsense schedule fails for every trainer; a schedule a
    trainer cannot do fails naming both; metrics.json carries the trainer's own count.
    Why it matters: a silent fallback would put the wrong schedule label on a heatmap cell.
    """
    import experiment
    import trainers
    from campaign.config_check import check_spec
    from campaign.results import load_experiment_metrics, save_experiment_metrics
    from trainers import TRAINER_REGISTRY

    import logging

    seed(0)
    log = logging.getLogger("test_update_schedule")
    asked = "make test-update-schedule\npytest tests/test_report_update_schedule.py -s"

    # 1. BPTT, 2 epochs; keep the trainer instance so metrics.json can be compared to its count
    built = []
    real = TRAINER_REGISTRY["bptt"]

    class Spy(real):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            built.append(self)

    TRAINER_REGISTRY["bptt"] = Spy
    try:
        out = tmp_path / "bptt"
        out.mkdir()
        metrics = experiment._train_and_evaluate(_spec(synthetic_dataset), out, log)
        save_experiment_metrics(out, metrics)
    finally:
        TRAINER_REGISTRY["bptt"] = real
    saved = load_experiment_metrics(out)
    trainer_count = built[0].update_count

    # 2. nonsense schedule: every registered trainer, caught at config-check time
    nonsense = {}
    for name in TRAINER_REGISTRY:
        spec = _spec("mnist", {"name": name, "update_schedule": "nonsense"})
        problems = check_spec(spec)
        nonsense[name] = any("update_schedule" in p and "nonsense" in p for p in problems)

    # 3. a schedule the trainer cannot do: constructor and config check both name trainer + schedule
    ctor_bptt = _error_of(
        lambda: TRAINER_REGISTRY["bptt"](
            network=_network_for("bptt"), lr=1e-3, batch_size=4, update_schedule="step"
        )
    )
    ctor_stsf = _error_of(
        lambda: TRAINER_REGISTRY["stsf"](
            network=_network_for("stsf"), lr=1e-3, batch_size=4, update_schedule="step"
        )
    )
    cfg_bptt = check_spec(_spec("mnist", {"name": "bptt", "update_schedule": "step"}))

    # 4. one batch through every registered trainer
    g = torch.Generator().manual_seed(0)
    data = (torch.rand(T, 4, 20, generator=g) < 0.5).float()
    target = torch.randint(0, 4, (4,), generator=g)
    table = {}
    for name, cls in TRAINER_REGISTRY.items():
        trainer = cls(network=_network_for(name), lr=1e-3, batch_size=4, seed=7)
        trainer.reset()
        trainer.train_sample(data, target)
        table[name] = (trainer.update_schedule, trainer.update_count)

    # OSTL / OTTT: the schedule follows their own flag (deferred / online_updates)
    flag = {}
    for name, kw in (("ostl", {"deferred": True}), ("ottt", {"online_updates": False})):
        tr = TRAINER_REGISTRY[name](network=_network_for(name), lr=1e-3, batch_size=4, **kw)
        tr.reset()
        tr.train_sample(data, target)
        bad = _error_of(
            lambda: TRAINER_REGISTRY[name](
                network=_network_for(name), lr=1e-3, batch_size=4, update_schedule="step", **kw
            )
        )
        flag[name] = (tr.update_schedule, tr.update_count, bad is not None)

    def count_ok(name):
        want = EXPECTED_PER_BATCH[name]
        got = table[name][1]
        return got == want

    default_ok = all(table[n][0] == "batch" for n in TRAINER_REGISTRY)

    show(
        "update schedule",
        asked,
        {
            "out": [
                f"bptt, {EPOCHS} epochs x {N_BATCHES} batches: trainer.update_count={trainer_count}, "
                f"metrics.json update_count={saved.get('update_count')}, "
                f"update_schedule={saved.get('update_schedule')}",
                f"schedule: nonsense -> config error for {sum(nonsense.values())}/{len(nonsense)} trainers",
                f"bptt + step -> {ctor_bptt}",
                f"stsf + step -> {ctor_stsf}",
                f"config check bptt + step -> {cfg_bptt[0] if cfg_bptt else None}",
            ]
            + [
                f"{n} with its batch flag: schedule={v[0]}, steps for one batch: {v[1]}, "
                f"asked for step -> error: {v[2]}"
                for n, v in flag.items()
            ]
            + [
                f"{n:9s} schedule={s:5s} steps for one batch of T={T}: {c}"
                for n, (s, c) in table.items()
            ],
        },
        {
            "BPTT, 2 epochs of N batches: update count = 2N, schedule batch": (
                saved.get("update_count") == EPOCHS * N_BATCHES
                and saved.get("update_schedule") == "batch"
            ),
            "every trainer in the registry, schedule: nonsense: config error": (
                len(nonsense) == len(TRAINER_REGISTRY) and all(nonsense.values())
            ),
            "trainer asked for a schedule it can't do: clear error naming trainer and schedule": (
                ctor_bptt is not None
                and "BPTT" in ctor_bptt
                and "step" in ctor_bptt
                and ctor_stsf is not None
                and "STSF" in ctor_stsf
                and "step" in ctor_stsf
                and len(cfg_bptt) == 1
                and "bptt" in cfg_bptt[0]
                and "step" in cfg_bptt[0]
            ),
            "count in metrics.json: equals the trainer's count": (
                saved.get("update_count") == trainer_count == EPOCHS * N_BATCHES
            ),
            "one batch through each trainer: steps as written down from the algorithms": all(
                count_ok(n) for n in TRAINER_REGISTRY
            ),
            "OSTL deferred / OTTT without online updates: schedule batch, 1 step per batch, step refused": all(
                v == ("batch", 1, True) for v in flag.values()
            ),
            "default schedule: every trainer reports batch": default_ok,
        },
    )
