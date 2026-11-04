"""Report for review fixes on the Optuna journal path (trial 0 and the trial budget).
CPU only, a few seconds.

Run with ``make test-optuna-robust``.

Seam: ``campaign.optuna_opt.run_study`` with ``storage: journal:<temp file>``; synthetic objective.
Case A: a journal with a stale RUNNING trial (a crashed worker) and a fresh re-run.
Case B: a journal whose study already holds the defaults trial, re-run, no marker file anywhere.
"""

import sys
from pathlib import Path

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

DEFAULTS = {"x": 0.5}


def _objective(trial) -> float:
    return trial.suggest_float("x", 0.0, 1.0)


def _run(journal, out, n_trials):
    from campaign.optuna_opt import run_study

    return run_study(
        "robust", {"n_trials": n_trials, "sampler": "random", "storage": f"journal:{journal}"},
        out, _objective, defaults=DEFAULTS,
    )


def test_optuna_robust_report(tmp_path):
    import optuna
    from optuna.trial import TrialState

    seed(0)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # Case A: a crashed worker left a RUNNING trial
    journal = tmp_path / "a.log"
    from campaign.optuna_opt import open_storage

    study = optuna.create_study(study_name="robust", storage=open_storage(f"journal:{journal}"))
    study.ask()  # never told: stays RUNNING
    _run(journal, tmp_path / "oa", 3)
    states = [t.state for t in optuna.load_study(
        study_name="robust", storage=open_storage(f"journal:{journal}")).get_trials(deepcopy=False)]
    n_done = sum(s == TrialState.COMPLETE for s in states)
    n_running = sum(s == TrialState.RUNNING for s in states)

    # Case B: run twice on the same journal; no marker file, defaults appear once
    journal_b = tmp_path / "b.log"
    _run(journal_b, tmp_path / "ob1", 2)
    _run(journal_b, tmp_path / "ob2", 4)
    trials_b = optuna.load_study(
        study_name="robust", storage=open_storage(f"journal:{journal_b}")).get_trials(deepcopy=False)
    n_default = sum(t.params.get("x") == DEFAULTS["x"] for t in trials_b)
    markers = sorted(p.name for p in tmp_path.glob("b.log.*"))

    show(
        "optuna robustness",
        "make test-optuna-robust\npytest tests/test_report_optuna_robust.py -s",
        {"numbers": [
            f"A: states {[s.name for s in states]}",
            f"B: trials {len(trials_b)}, with defaults {n_default}, side files {markers}",
        ]},
        {
            "stale RUNNING trial: 3 finished trials still reached": n_done >= 3 and n_running == 1,
            "re-run of the same journal: defaults enqueued once": n_default == 1,
            "re-run reaches the larger budget (4 trials)": len(trials_b) == 4,
            "no .defaults marker file": not any(m.endswith(".defaults") for m in markers),
        },
    )
    assert n_done >= 3 and n_default == 1
