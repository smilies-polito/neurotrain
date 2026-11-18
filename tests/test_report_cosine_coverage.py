"""Report for FW9 coverage: the cosine schedule reaches every trainer's optimizer. CPU only, seconds.

Run with ``make test-cosine-coverage``.

Seam: ``experiment._train_and_evaluate`` for each of the ten trainers built from the default
trainer YAML (only the dataset is swapped for a synthetic loader, the network is a tiny fc_snn, r_snn for e-prop),
1 epoch. ``CosineAnnealingLR`` is spied on; the garbage collector independently lists every
``torch.optim.Optimizer`` alive after the run, wherever the trainer keeps it. Expected: each of
them holds a scheduler, or the trainer has none (hand-written SGD, ``use_optimizer`` false) and
``experiment`` warned.
"""

import gc
import logging
import sys
from pathlib import Path

import torch

from helpers import build_campaign
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

YAML = """
cov:
  opt: false
  trainer: {{name: {name}}}
  model: {{name: {model}, in_shape: [20], num_classes: 4, hidden_sizes: [8]}}
  dataset: {{name: MNIST, T: 5}}
  runtime: {{epochs: 1, device: cpu, seed: 0, batch_size: 4, neurobench: false}}
"""


def _shaped_loader(base_name, shape):
    """Register a copy of the synthetic loader whose frames are reshaped to ``shape``; return its name."""
    from datasets import LOADER_REGISTRY

    base = LOADER_REGISTRY[base_name]

    def loader(**kw):  # same signature as the synthetic loader; removed from the registry after the run
        return tuple([(d.reshape(*d.shape[:2], *shape), t) for d, t in split] for split in base(**kw))

    name = f"{base_name}_shaped"
    LOADER_REGISTRY[name] = loader
    return name


def _run_one(name, synthetic_dataset, tmp_path, caplog):
    import dataclasses

    import experiment

    yaml = YAML.format(name=name, model="r_snn" if name == "eprop" else "fc_snn")
    if name == "eprop_conv":  # a conv network on the same 20 features, shaped [1, 4, 5]
        yaml = yaml.replace("{name: fc_snn, in_shape: [20], num_classes: 4, hidden_sizes: [8]}",
                            "{name: conv_snn, in_shape: [1, 4, 5], num_classes: 4, channels: [4], kernel_sizes: [3], "
                            "pool_sizes: [2], paddings: [1]}")
        synthetic_dataset = _shaped_loader(synthetic_dataset, (1, 4, 5))
    spec = build_campaign(tmp_path, yaml)[0]
    spec = dataclasses.replace(spec, dataset={"name": synthetic_dataset, "T": 5})
    out = tmp_path / name
    out.mkdir()
    made, real = [], torch.optim.lr_scheduler.CosineAnnealingLR

    class Spy(real):
        def __init__(self, opt, *a, **kw):
            super().__init__(opt, *a, **kw)
            made.append(opt)

    before = {id(o) for o in gc.get_objects() if isinstance(o, torch.optim.Optimizer)}
    torch.optim.lr_scheduler.CosineAnnealingLR = Spy
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING):
            experiment._train_and_evaluate(spec, out, logging.getLogger("test_cosine_coverage"))
    finally:
        torch.optim.lr_scheduler.CosineAnnealingLR = real
    if name == "eprop_conv":
        from datasets import LOADER_REGISTRY

        LOADER_REGISTRY.pop(synthetic_dataset)
    alive = [o for o in gc.get_objects()
             if isinstance(o, torch.optim.Optimizer) and id(o) not in before]
    warned = any("no torch optimizer" in r.getMessage() for r in caplog.records)
    return alive, made, warned


def test_cosine_coverage_report(synthetic_dataset, tmp_path, caplog):
    from trainers import TRAINER_REGISTRY

    seed(0)
    rows, checks = [], {}
    for name in TRAINER_REGISTRY:
        alive, made, warned = _run_one(name, synthetic_dataset, tmp_path, caplog)
        scheduled = all(any(o is m for m in made) for o in alive)
        ok = (scheduled and bool(alive)) or (not alive and warned)
        rows.append(f"{name}: optimizers alive {len(alive)}, scheduled {len(made)}, warned {warned}")
        checks[f"{name}: every optimizer is scheduled, or none exists and experiment warned"] = ok
    show("cosine coverage", "make test-cosine-coverage\npytest tests/test_report_cosine_coverage.py -s",
         {"numbers": rows}, checks)
