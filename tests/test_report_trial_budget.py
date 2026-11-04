"""Report for FW4: the trial budget and trial 0 = defaults. CPU only, a few seconds.

Run with ``make test-trial-budget``.

Seam: ``build_campaign`` (YAML -> ExperimentSpec) and ``experiment.main`` for a short synthetic
Optuna study on a minimal FC network. The sampler and pruner are read from the returned study.
"""

import dataclasses
import sys
from pathlib import Path


from helpers import build_campaign
from progress import track
from show import seed, show

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

N_TRIALS = 6
WARMUP = 10

YAML = f"""
trial_budget:
  opt: true
  trainer:
    name: bptt
    lr: {{value: 0.003, type: float, min: 0.0001, max: 0.01, log: true}}
  model:
    name: fc_snn
    in_shape: [20]
    num_classes: 4
    hidden_sizes: {{value: [8], type: categorical, list: [[8], [16], [8, 8]]}}
  dataset:
    name: MNIST
    T: 5
  runtime: {{epochs: 1, device: cpu, seed: 0, batch_size: 4, neurobench: false}}
  optuna:
    n_trials: {N_TRIALS}
    direction: maximize
    sampler: tpe
    pruner: {{type: median, n_warmup_steps: {WARMUP}}}
"""


def test_trial_budget_report(synthetic_dataset, tmp_path, monkeypatch):
    """One 6-trial TPE study: trial 0 is the defaults, the count is the configured one."""
    import experiment
    import optuna

    seed(0)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    specs = build_campaign(tmp_path, YAML)
    # the campaign resolves the real MNIST defaults; the study then trains on the synthetic loader
    spec = dataclasses.replace(specs[0], dataset={"name": synthetic_dataset, "T": 5})
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(spec.to_json())
    out = tmp_path / "out"
    out.mkdir()
    from campaign import optuna_opt

    real_run_study, studies = optuna_opt.run_study, []

    def recording_run_study(*args, **kwargs):
        studies.append(real_run_study(*args, **kwargs))
        return studies[-1]

    monkeypatch.setattr(optuna_opt, "run_study", recording_run_study)
    for _ in track([0], label="short study", total=1):
        experiment.main(str(spec_path), str(out))
    study = studies[0]
    trials = sorted(study.trials, key=lambda t: t.number)
    t0 = trials[0].params
    # beta and threshold come from the fc_snn default YAML (0.9, 1.0)
    wanted = {
        "trainer.lr": 0.003,
        "model.hidden_sizes": "[8]",
        "model.beta": 0.9,
        "model.threshold": 1.0,
    }
    sampler = study.sampler
    pruner = study.pruner
    startup = sampler._n_startup_trials
    warmup = pruner._n_warmup_steps
    later = [t.params for t in trials[1:]]

    show(
        "trial budget",
        "make test-trial-budget\npytest tests/test_report_trial_budget.py -s",
        {
            "asked": [
                f"campaign built from YAML: optuna.n_trials = {N_TRIALS}, sampler tpe",
                "tunables with a default: lr 0.003, hidden_sizes [8], beta 0.9, threshold 1.0",
                "synthetic data, FC 20-8-4, 1 epoch per trial",
            ],
            "numbers": [
                f"trial 0 parameters: {t0}",
                f"trial 1.. parameters: {later[:2]} ...",
                f"trials in the study: {len(trials)}",
                f"TPE n_startup_trials: {startup}",
                f"pruner: {type(pruner).__name__}, warm-up steps {warmup}",
            ],
        },
        {
            "trial 0 parameters → equal to the defaults": t0 == wanted,
            "later trials → not all equal to the defaults": any(p != wanted for p in later),
            f"study trial count → the configured number ({N_TRIALS})": len(trials) == N_TRIALS,
            "TPE n_startup_trials → 10": startup == 10,
            f"pruner warm-up → as configured ({WARMUP})": warmup == WARMUP,
        },
    )


def test_defaults_without_pruner_settings(synthetic_dataset, tmp_path):
    """A bare ``pruner: median`` warms up for 10 epochs, the table value."""
    from campaign.optuna_opt import _build_pruner

    assert _build_pruner("median")._n_warmup_steps == 10
