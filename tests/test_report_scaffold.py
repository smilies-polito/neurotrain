"""Report for the test scaffold: the shared helpers, shown on one tiny sample. CPU only, ~2 s.

Run with ``make test-scaffold``.
"""

import time

from rich.console import Console

from progress import track
from show import seed, show, sparkline


def test_scaffold_report(synthetic_dataset, fake_trial, tmp_campaign):
    seed(0)
    from datasets import LOADER_REGISTRY
    from optuna.exceptions import TrialPruned

    asked = "make test-scaffold\npytest tests/test_report_scaffold.py -s"

    # synthetic loader, one batch
    train, _, _ = LOADER_REGISTRY[synthetic_dataset](batch_size=4, T=6)
    x, y = next(iter(train))

    # fake trial, prune mode: the epoch loop asks should_prune() and raises, as Optuna code does
    trial = fake_trial("prune", after=1)
    trial.report(0.5, step=0)
    not_yet = trial.should_prune()
    trial.report(0.5, step=1)
    pruned = False
    try:
        if trial.should_prune():
            raise TrialPruned()
    except TrialPruned:
        pruned = True

    # fake trial, raise mode
    raised = False
    try:
        fake_trial("raise").report(0.5, step=0)
    except RuntimeError:
        raised = True

    # YAML -> campaign
    specs = tmp_campaign("""
        scaffold_demo:
          trainer: {name: bptt}
          model: {name: fc_snn, hidden_sizes: [8]}
          dataset: {name: MNIST, T: 4}
          runtime: {epochs: 1, device: cpu, seed: 0}
        """)

    # progress bar over 20 dummy steps
    console = Console(record=True, width=70)
    steps = 0
    for _ in track(range(20), label="dummy", console=console):
        time.sleep(0.02)
        steps += 1
    bar_lines = [ln for ln in console.export_text().splitlines() if ln.strip()]

    show(
        "scaffold",
        asked,
        {
            "in": [
                f"batch   {list(x.shape)}  [time, batch, features]",
                f"labels  {y.tolist()}",
                "sample  " + sparkline(x[:, 0].flatten()),
            ],
            "out": [f"specs built  {len(specs)}", f"progress     {bar_lines[-1]}"],
        },
        {
            "asked panel shows the command that was run": "make test-scaffold" in asked,
            "synthetic loader, one batch: shape [time, batch, features], CPU, no download": (
                x.ndim == 3
                and x.shape[0] == 6
                and x.shape[1] == 4
                and x.device.type == "cpu"
            ),
            "fake trial, prune mode: raises TrialPruned when asked": pruned
            and not not_yet,
            "fake trial, raise mode: raises when asked": raised,
            "campaign built from a temp YAML": len(specs) == 1,
            "progress bar over 20 dummy steps: reaches 20/20 and shows a time-left number": (
                steps == 20 and "20/20" in bar_lines[-1] and "s left" in bar_lines[-1]
            ),
        },
    )
