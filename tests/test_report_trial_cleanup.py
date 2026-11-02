"""Report for FW11: a trial leaves no snntorch neurons behind. CPU only, a few seconds.

Run with ``make test-trial-cleanup``.

Seam: the single training-and-evaluation function of ``experiment.py`` (``_train_and_evaluate``),
run on a minimal FC network with the synthetic loader, normally, pruned after epoch 1, and
with a trial that raises.
"""

import logging
import sys
from pathlib import Path

from optuna.exceptions import TrialPruned
from snntorch import SpikingNeuron

from progress import track
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _spec(dataset: str, epochs: int = 2):
    from campaign.experiment_spec import ExperimentSpec

    return ExperimentSpec(
        name="cleanup_demo",
        opt=False,
        trainer={"name": "bptt", "lr": 1e-3},
        model={
            "name": "fc_snn",
            "in_shape": (20,),
            "num_classes": 4,
            "hidden_sizes": [8],
        },
        dataset={"name": dataset, "T": 5},
        runtime={
            "epochs": epochs,
            "device": "cpu",
            "seed": 0,
            "batch_size": 4,
            "neurobench": False,
        },
    )


def test_trial_cleanup_report(synthetic_dataset, fake_trial, tmp_path):
    """Every way a trial can end (done, pruned, raised) leaves ``SpikingNeuron.instances`` empty,
    the original exception still reaches the caller, and the list never grows from trial to trial.
    Why it matters: the list keeps every neuron (and its state tensors) alive for the whole study.
    """
    import experiment

    seed(0)
    log = logging.getLogger("test_trial_cleanup")
    asked = "make test-trial-cleanup\npytest tests/test_report_trial_cleanup.py -s"
    SpikingNeuron.instances.clear()

    def run(trial):
        before = len(SpikingNeuron.instances)
        err = None
        try:
            experiment._train_and_evaluate(
                _spec(synthetic_dataset), tmp_path, log, trial=trial
            )
        except BaseException as e:  # noqa: BLE001 - the test inspects what propagates
            err = e
        return before, len(SpikingNeuron.instances), err

    runs = {}
    plan = {
        "normal": lambda: fake_trial(),
        "pruned after epoch 1": lambda: fake_trial("prune", after=1),
        "raises": lambda: fake_trial("raise", after=1),
    }
    for label in track(plan, label="trials", total=len(plan)):
        runs[label] = run(plan[label]())

    # three more trials in a row: the list must never grow between trials
    lengths = []
    for _ in track(range(3), label="in a row", total=3):
        run(fake_trial())
        lengths.append(len(SpikingNeuron.instances))

    n, p, r = runs["normal"], runs["pruned after epoch 1"], runs["raises"]
    show(
        "trial cleanup",
        asked,
        {
            "numbers": [
                f"neuron list length before -> after, {k}: {v[0]} -> {v[1]}  ({type(v[2]).__name__})"
                for k, v in runs.items()
            ]
            + [f"three trials in a row, list length after each: {lengths}"],
        },
        {
            "neuron list length before -> after, normal trial: after = 0": n[2] is None
            and n[1] == 0,
            "same, trial pruned after epoch 1: after = 0, TrialPruned still reaches Optuna": (
                p[1] == 0 and isinstance(p[2], TrialPruned)
            ),
            "same, trial that raises: after = 0, the original exception still propagates": (
                r[1] == 0
                and isinstance(r[2], RuntimeError)
                and "asked to raise" in str(r[2])
            ),
            "three trials in a row: list length never grows between trials": lengths
            == [0, 0, 0],
        },
    )
