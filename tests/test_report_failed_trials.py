"""Report for ticket 05 (D10, D11): a numerical divergence is a FAIL trial and the worker carries
on; any other exception stops the worker; a study at its budget runs nothing when reopened. CPU
only, a few seconds.

Run with ``make test-failed-trials``.

Seam: ``campaign.optuna_opt.run_study`` on a temp journal with a synthetic objective that counts
its calls. The trial table is the ``optuna/trials.csv`` the study writes.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
for p in (_ROOT, _ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

N_TRIALS = 10
PRUNER = {"type": "percentile", "percentile": 75, "n_warmup_steps": 2, "n_startup_trials": 3}


def _make_objective(raise_on=None, prune_from=None):
    """Objective that counts calls; call ``k`` (1-based) raises ``raise_on[k]``."""
    import optuna

    calls = []

    def objective(trial) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        calls.append(trial.number)
        k = len(calls)
        if raise_on and k in raise_on:
            raise raise_on[k]
        if prune_from is not None and k >= prune_from:
            for epoch in range(1, 4):
                trial.report(-1.0, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        else:
            for epoch in range(1, 4):
                trial.report(x, step=epoch)
        return x

    return objective, calls


def _run(tmp_path, name, objective, n_trials=N_TRIALS):
    from campaign.optuna_opt import run_study

    out = tmp_path / name
    out.mkdir(exist_ok=True)
    cfg = {"n_trials": n_trials, "sampler": "random", "seed": 0,
           "storage": f"journal:{tmp_path / (name + '.log')}", "pruner": PRUNER}
    return run_study(name, cfg, out, objective, defaults={"x": 0.5}), out


def _states(out: Path) -> Counter:
    with open(out / "optuna" / "trials.csv") as f:
        return Counter(row["state"] for row in csv.DictReader(f))


def test_failed_trials_report(tmp_path):
    import optuna

    seed(0)
    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    asked = "make test-failed-trials\npytest tests/test_report_failed_trials.py -s"

    # divergence on call 3 of 10
    obj, calls = _make_objective({3: FloatingPointError("OTTT: non-finite gradient; diverged")})
    study, out = _run(tmp_path, "diverge", obj)
    states = [t.state.name for t in study.get_trials(deepcopy=False)]
    diverge_ok = len(calls) == N_TRIALS and states.count("FAIL") == 1 and states[2] == "FAIL"

    # generic error on call 3
    obj, calls_rt = _make_objective({3: RuntimeError("CUDA out of memory")})
    raised = None
    try:
        _run(tmp_path, "oom", obj)
    except RuntimeError as e:
        raised = e
    stopped_ok = raised is not None and "out of memory" in str(raised) and len(calls_rt) == 3

    # reopen at budget
    obj_again, calls_again = _make_objective()
    _run(tmp_path, "diverge", obj_again)
    at_budget_ok = calls_again == []

    # reopen below budget: study with 6 finished trials, budget raised to 10
    obj6, calls6 = _make_objective()
    _run(tmp_path, "partial", obj6, n_trials=6)
    obj_rest, calls_rest = _make_objective()
    _run(tmp_path, "partial", obj_rest, n_trials=N_TRIALS)
    remainder_ok = len(calls6) == 6 and len(calls_rest) == N_TRIALS - 6

    # counts by state: complete, pruned and failed in one study
    obj_mix, calls_mix = _make_objective({4: FloatingPointError("diverged")}, prune_from=6)
    _, out_mix = _run(tmp_path, "mixed", obj_mix)
    counts = _states(out_mix)
    counts_ok = (
        counts["FAIL"] == 1 and counts["PRUNED"] >= 1 and counts["COMPLETE"] >= 1
        and sum(counts.values()) == N_TRIALS
    )

    show(
        "failed trials and finished studies",
        asked,
        {
            "numbers": [
                f"divergence on call 3: {len(calls)} calls, states {dict(Counter(states))}",
                f"RuntimeError on call 3: {len(calls_rt)} calls, error reached caller: {raised!r}",
                f"reopen at budget ({N_TRIALS}): {len(calls_again)} objective calls",
                f"reopen 6 -> {N_TRIALS}: {len(calls_rest)} objective calls",
                f"trial table of the mixed study: {dict(counts)}",
            ],
        },
        {
            "objective raises the divergence error on call 3 of 10: 10 calls, one FAIL, study finishes": diverge_ok,
            "objective raises a generic RuntimeError: worker stops, the error reaches the caller": stopped_ok,
            "reopen a study at its budget: zero objective calls": at_budget_ok,
            "reopen a study below its budget: runs only the remainder": remainder_ok,
            "trial counts by state: COMPLETE, PRUNED and FAIL listed in the trial table": counts_ok,
        },
    )
    assert diverge_ok and stopped_ok and at_budget_ok and remainder_ok and counts_ok
