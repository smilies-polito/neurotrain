"""Report: the spiking head and the ``out_integrator`` key are gone. Run with
``make test-integrator-head-contract``. CPU only, synthetic data, no download, seconds.

Seams: the campaign build (a config that sets ``out_integrator``), a text search of ``src/`` outside
``src/networks`` for prediction code reading output spikes, and ``experiment._train_and_evaluate`` on
the synthetic loader for every registered trainer on each network it supports.
"""

import logging
import re
import sys
import tempfile
from pathlib import Path

import pytest
import torch

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

T, B, C = 4, 4, 3
MODELS = {
    "fc_snn": dict(name="fc_snn", in_shape=[20], num_classes=C, hidden_sizes=[8]),
    "r_snn": dict(name="r_snn", in_shape=[20], num_classes=C, hidden_sizes=[8]),
    "conv_snn": dict(
        name="conv_snn", in_shape=[1, 8, 8], num_classes=C,
        channels=[4], kernel_sizes=[3], pool_sizes=[2], paddings=[1],
    ),
}
# What each trainer can be built on today (the others raise at construction; not an integrator-head matter).
SUPPORTED = {
    "bptt": ("fc_snn", "r_snn", "conv_snn"),
    "ottt": ("fc_snn", "r_snn", "conv_snn"),
    "tp": ("fc_snn", "r_snn", "conv_snn"),
    "decolle": ("fc_snn", "r_snn", "conv_snn"),
    "tess": ("fc_snn", "conv_snn"),
    "stsf": ("fc_snn", "r_snn"),
    "ostl": ("fc_snn", "r_snn"),
    "osttp": ("fc_snn", "r_snn"),
    "esd_rtrl": ("fc_snn", "r_snn", "conv_snn"),
    "etlp": ("fc_snn", "r_snn"),
    "eprop": ("r_snn",),
}
# Prediction code that reads output spikes: the output spike list, or a spike-count argmax.
SPIKE_READ = re.compile(r"spk_rec\[-1\]|spks\[-1\]|(?:spk_sum|spike_count|output_sum)\.argmax")


def _config_error(tmp_campaign, model_name: str) -> str:
    from campaign.experiment_spec import ConfigError

    text = f"""
    e:
      trainer: {{name: bptt}}
      model:
        name: {model_name}
        out_integrator: true
      dataset: {{name: MNIST}}
      runtime: {{epochs: 1, device: cpu, seed: 0}}
    """
    with pytest.raises(ConfigError) as info:
        tmp_campaign(text)
    return str(info.value)


def _prediction_reads_of_spikes() -> list[str]:
    src = _ROOT / "src"
    hits = []
    for path in sorted(src.rglob("*.py")):
        if "networks" in path.relative_to(src).parts:
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if SPIKE_READ.search(code):
                hits.append(f"{path.relative_to(src)}:{n}: {line.strip()}")
    return hits


def _run(trainer: str, model: str, loader_shape) -> str:
    import experiment
    from campaign.experiment_spec import ExperimentSpec
    from datasets import LOADER_REGISTRY

    g = torch.Generator().manual_seed(0)

    def make():
        return [
            ((torch.rand(T, B, *loader_shape, generator=g) < 0.3).float(), torch.randint(0, C, (B,), generator=g))
            for _ in range(2)
        ]

    LOADER_REGISTRY["synthetic"] = lambda batch_size=B, T=T, **_kw: (make(), make(), make())
    spec = ExperimentSpec(
        name=f"{trainer}_{model}", opt=False,
        trainer={"name": trainer, "lr": 1e-3}, model=dict(MODELS[model]),
        dataset={"name": "synthetic", "T": T},
        runtime={"epochs": 1, "device": "cpu", "seed": 1, "batch_size": B, "metrics": False},
    )
    try:
        experiment._train_and_evaluate(spec, Path(tempfile.mkdtemp()), logging.getLogger("integrator_head_contract"))
    except Exception as e:  # noqa: BLE001 - shown in the report
        return f"{type(e).__name__}: {str(e)[:80]}"
    finally:
        LOADER_REGISTRY.pop("synthetic", None)
    return "ok"


def test_integrator_head_contract_report(tmp_campaign):
    """No network takes `out_integrator`; nothing outside the networks predicts from output spikes;
    every trainer still runs one epoch on each network it supports.
    Why it matters: one head and one prediction rule for every trainer, so a gap comes from the rule.
    """
    seed(0)
    asked = (
        "make test-integrator-head-contract\npytest tests/test_report_integrator_head_contract.py -s\n"
        f"config key out_integrator on fc_snn, r_snn, conv_snn; search of src/ outside networks; "
        f"{sum(len(v) for v in SUPPORTED.values())} trainer x network cells, 1 synthetic epoch, T={T}, batch={B}"
    )
    lines, checks = [], {}

    msgs = {m: _config_error(tmp_campaign, m) for m in MODELS}
    for m, msg in msgs.items():
        lines.append(f"{m:9s} -> {msg.splitlines()[1].strip()[:110]}")
    checks["config with out_integrator -> fails, naming the key"] = all("out_integrator" in x for x in msgs.values())

    hits = _prediction_reads_of_spikes()
    lines += [f"spike read: {h}" for h in hits] or ["spike reads outside src/networks: none"]
    checks["prediction code outside the networks reading spk_rec[-1] / mem_rec[-1] -> none"] = not hits

    results = {}
    for trainer, nets in SUPPORTED.items():
        for net in nets:
            shape = MODELS[net]["in_shape"]
            results[(trainer, net)] = _run(trainer, net, shape)
    bad = {k: v for k, v in results.items() if v != "ok"}
    lines.append(f"cells run: {len(results) - len(bad)}/{len(results)}")
    lines += [f"{t} on {n}: {v}" for (t, n), v in bad.items()]
    checks["every registered trainer on FC/RC/Conv it supports, 1 synthetic epoch -> runs"] = not bad
    show("integrator head contract", asked, {"out": lines}, checks)
