"""Report for ticket 04 (D8, D9): workers sharing a journal draw their own proposals, and the
pruner config accepts a percentile pruner. CPU only, under a minute.

Run with ``make test-sampler-and-pruner``.

Seams: ``campaign.optuna_opt.run_study`` called by 8 real worker processes on a temp journal
(synthetic objective, TPE sampler), twice in one process on the default SQLite storage with a fixed
seed (compared with a plain Optuna TPE study built with that seed), and ``_build_pruner`` driven by
scripted trials that report epoch by epoch.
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

N_WORKERS = 8
N_TRIALS = 40
SEED = 7
DEFAULTS = {"x": 0.5, "y": 0.5}
PRUNER_CFG = {"type": "percentile", "percentile": 75, "n_warmup_steps": 15, "n_startup_trials": 10}


def _objective(trial) -> float:
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", 0.0, 1.0)
    time.sleep(0.05)  # lets the other workers ask while this trial is running
    return -((x - 0.3) ** 2 + (y - 0.7) ** 2)


def _worker(journal: str, out_dir: str) -> None:
    from campaign.optuna_opt import run_study

    run_study(
        spec_name="sampler_demo",
        optuna_cfg={
            "n_trials": N_TRIALS, "sampler": "tpe", "seed": SEED, "storage": f"journal:{journal}",
        },
        out_dir=Path(out_dir),
        objective=_objective,
        defaults=DEFAULTS,
    )


def _single_process_proposals(tmp_path, tag):
    from campaign.optuna_opt import run_study

    study = run_study(
        f"single_{tag}", {"n_trials": 15, "sampler": "tpe", "seed": SEED},
        tmp_path / tag, _objective, defaults=DEFAULTS,
    )
    return [(t.params["x"], t.params["y"]) for t in study.get_trials(deepcopy=False)]


def _reference_proposals():
    import optuna

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10)
    )
    study.enqueue_trial(DEFAULTS)
    study.optimize(_objective, n_trials=15)
    return [(t.params["x"], t.params["y"]) for t in study.get_trials(deepcopy=False)]


def _scripted_pruning():
    """10 complete trials with flat curves 0.1 ... 1.0; then scripted trials."""
    import optuna
    from campaign.optuna_opt import _build_pruner

    pruner = _build_pruner(dict(PRUNER_CFG))
    study = optuna.create_study(direction="maximize", pruner=pruner)
    for i in range(10):
        t = study.ask()
        for epoch in range(1, 31):
            t.report(0.1 * (i + 1), step=epoch)
        study.tell(t, 0.1 * (i + 1))
    weak = study.ask()
    weak.report(0.05, step=14)
    weak_14 = bool(weak.should_prune())
    weak.report(0.05, step=15)
    weak_15 = bool(weak.should_prune())
    strong = study.ask()
    strong.report(0.9, step=15)
    strong_15 = bool(strong.should_prune())
    return pruner, weak_14, weak_15, strong_15


def test_sampler_and_pruner_report(tmp_path):
    import optuna

    seed(0)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    journal = tmp_path / "study.log"
    asked = "make test-sampler-and-pruner\npytest tests/test_report_sampler_and_pruner.py -s"
    ctx = mp.get_context("fork")
    procs = []
    for i in track(range(N_WORKERS), label="starting workers", total=N_WORKERS):
        out = tmp_path / f"worker{i}"
        out.mkdir()
        pr = ctx.Process(target=_worker, args=(str(journal), str(out)))
        pr.start()
        procs.append(pr)
    for pr in procs:
        pr.join(300)
    codes = [pr.exitcode for pr in procs]

    from campaign.optuna_opt import open_storage

    study = optuna.load_study(study_name="sampler_demo", storage=open_storage(f"journal:{journal}"))
    trials = study.get_trials(deepcopy=False)
    keys = [tuple(sorted(t.params.items())) for t in trials]
    n_distinct = len(set(keys))
    trial0 = next(t for t in trials if t.number == 0)
    n_default = sum(1 for t in trials if t.params == DEFAULTS)

    first = _single_process_proposals(tmp_path, "a")
    second = _single_process_proposals(tmp_path, "b")
    reference = _reference_proposals()

    pruner, weak_14, weak_15, strong_15 = _scripted_pruning()
    built = (
        type(pruner).__name__,
        getattr(pruner, "_percentile", None),
        getattr(pruner, "_n_warmup_steps", None),
        getattr(pruner, "_n_startup_trials", None),
    )

    show(
        "sampler and pruner",
        asked,
        {
            "numbers": [
                f"worker exit codes: {codes}",
                f"trials in the journal: {len(trials)}, distinct parameter sets: {n_distinct}",
                f"trial 0 params: {trial0.params}, trials equal to the defaults: {n_default}",
                f"single process, seed {SEED}, two runs: {len(first)} proposals each",
                f"pruner built: {built}",
                f"weak trial pruned at epoch 14 / 15: {weak_14} / {weak_15}",
                f"strong trial pruned at epoch 15: {strong_15}",
            ],
        },
        {
            "8 workers, 40-trial study: no two trials share a full parameter set": (
                set(codes) == {0} and len(trials) >= N_TRIALS and n_distinct == len(trials)
            ),
            "trial 0: the defaults, once": trial0.params == DEFAULTS and n_default == 1,
            "single process, same seed twice: same proposals as before this ticket": (
                first == second == reference
            ),
            "pruner: percentile 75, warm-up 15, 10 start-up trials: builds with those values": (
                built == ("PercentilePruner", 75, 15, 10)
            ),
            "scripted trial in the bottom quarter at epoch 14, then 15: kept, then pruned": (
                weak_14 is False and weak_15 is True
            ),
            "scripted trial above the bottom quarter at epoch 15: kept": strong_15 is False,
        },
    )
    assert n_distinct == len(trials) and first == second == reference
    assert built == ("PercentilePruner", 75, 15, 10) and (weak_14, weak_15, strong_15) == (False, True, False)
