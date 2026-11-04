"""Report for ticket 16 (D22): several Optuna workers share one study through a journal file.
CPU only, a few seconds.

Run with ``make test-parallel-optuna``.

Seam: ``campaign.optuna_opt.run_study`` called by two local worker processes with
``storage: journal:<temp file>`` and the same study name; synthetic objective, no training.
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

from progress import track
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

N_TRIALS = 4
DEFAULTS = {"trainer.lr": 1e-3}


def _objective(trial) -> float:
    lr = trial.suggest_float("trainer.lr", 1e-5, 1e-1, log=True)
    time.sleep(0.3)  # long enough for the other worker to ask for its own trial
    return lr


def _worker(journal: str, out_dir: str) -> None:
    from campaign.optuna_opt import run_study

    run_study(
        spec_name="parallel_demo",
        optuna_cfg={
            "n_trials": N_TRIALS,
            "sampler": "random",
            "seed": None,
            "storage": f"journal:{journal}",
        },
        out_dir=Path(out_dir),
        objective=_objective,
        defaults=DEFAULTS,
    )


def test_parallel_optuna_report(tmp_path):
    """Two worker processes join one study; then read the journal back."""
    import optuna

    seed(0)
    journal = tmp_path / "study.log"
    asked = "make test-parallel-optuna\npytest tests/test_report_parallel_optuna.py -s"
    ctx = mp.get_context("fork")
    procs = []
    for i in track(range(2), label="starting workers", total=2):
        out = tmp_path / f"worker{i}"
        out.mkdir()
        pr = ctx.Process(target=_worker, args=(str(journal), str(out)))
        pr.start()
        procs.append(pr)
    for pr in procs:
        pr.join(120)
    codes = [pr.exitcode for pr in procs]

    from campaign.optuna_opt import open_storage

    study = optuna.load_study(study_name="parallel_demo", storage=open_storage(f"journal:{journal}"))
    trials = study.get_trials(deepcopy=False)
    numbers = sorted(t.number for t in trials)
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    trial0 = next(t for t in trials if t.number == 0)
    n_default = sum(1 for t in trials if t.params.get("trainer.lr") == DEFAULTS["trainer.lr"])

    show(
        "parallel optuna",
        asked,
        {
            "numbers": [
                f"worker exit codes: {codes}",
                f"trial numbers in the journal: {numbers}",
                f"completed trials: {len(done)}",
                f"trial 0 params: {trial0.params}",
                f"trials with the default value: {n_default}",
            ],
        },
        {
            "two workers, 4-trial study: 4 distinct trials, none lost or duplicated": (
                codes == [0, 0] and numbers == list(range(N_TRIALS)) and len(done) == N_TRIALS
            ),
            "trial 0 = defaults with two workers: enqueued once": (
                trial0.params == DEFAULTS and n_default == 1
            ),
        },
    )
    assert numbers == list(range(N_TRIALS)) and n_default == 1
