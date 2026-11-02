# Tests index

Run everything with `make test`, one report with `make test-<name>`. The command that enters the
environment is the `RUN` variable in the `Makefile` (default `.venv/bin/`; `RUN=` inside an
already-active env; the container command on HPC). All tests are CPU-only and need no download.

## How to read a report

A report follows one sample through one component, in coloured panels, in this order:
**asked** (the command and its inputs, yellow) -> **in / through / out** (what came out at each
step, cyan) -> **numbers** (counts) -> **checks** (green `PASS` or red `FAIL`, one line per Expect
line). Any `FAIL` fails the test. Under `make test`, a line `tests ━━━ n/total · ~N s left` follows
each test; the time left comes from the previous run, so the first run shows a count only.

## Shared helpers (tests/)

- `show.py`: `seed`, `show`, `sparkline`, `layer_table` (report helper from the `human-check` skill).
- `progress.py`: `track(iterable, label, total=None, console=None)`, a bar with `done/total · ~N s left`.
- `helpers.py`: `write_yaml`, `build_campaign`, `synthetic_loader`, `FakeTrial`.
- `conftest.py`: fixtures `tmp_campaign`, `synthetic_dataset`, `fake_trial`, and the suite bar.

## Entries

### test_report_scaffold.py  (`make test-scaffold`)
Checks the shared helpers themselves: synthetic loader, fake trial, YAML-to-campaign, progress bar.
Expected:
- `PASS asked panel shows the command that was run`
- `PASS synthetic loader, one batch: shape [time, batch, features], CPU, no download`
- `PASS fake trial, prune mode: raises TrialPruned when asked`
- `PASS fake trial, raise mode: raises when asked`
- `PASS campaign built from a temp YAML`
- `PASS progress bar over 20 dummy steps: reaches 20/20 and shows a time-left number`

### test_report_pinned_versions.py  (`make test-pinned-versions`)
FW12. Checks that snntorch and tonic are pinned to one exact version each, identically in
`requirements.txt`, `pyproject.toml` and the container `.def`; that the installed versions match;
and that a saved run config (`config.yaml`, under `runtime`) records both versions.
Expected:
- `PASS snntorch and tonic in requirements / pyproject / container: one exact version each, the same in all three files`
- `PASS installed versions match the pins`
- `PASS a saved run config contains the snntorch and tonic versions`
### test_report_trial_cleanup.py  (`make test-trial-cleanup`)
FW11. Runs the training-and-evaluation function of `experiment.py` on a minimal FC network with the synthetic loader (CPU): normal, pruned after epoch 1, raising, then three trials in a row. Checks snntorch `SpikingNeuron.instances` is empty after each and that the original exception still propagates.
Expected:
- `PASS neuron list length before -> after, normal trial: after = 0`
- `PASS same, trial pruned after epoch 1: after = 0, TrialPruned still reaches Optuna`
- `PASS same, trial that raises: after = 0, the original exception still propagates`
- `PASS three trials in a row: list length never grows between trials`
### test_report_strict_constructors.py  (`make test-strict-constructors`)
FW2a. Every registered trainer, network (incl. `vgg9`) and loader refuses an argument it doesn't have
(`TypeError` naming it) instead of dropping it, and no signature takes `**kwargs`. Every trainer builds
from the shared contract alone: `network`, `lr`, `batch_size`.
Expected:
- `PASS each trainer, built with an extra key 'not_a_key': TypeError naming the key`
- `PASS each network (incl. vgg9), built with an extra key: TypeError naming the key`
- `PASS signatures of every registered trainer, network, loader: none accepts **kwargs`
- `PASS each trainer, built with network / lr / batch_size only: builds`
### test_report_config_precedence.py  (`make test-config-precedence`)
Checks that a value the user writes in an experiment config wins over the default model YAML, including its trainer section, whether written flat or under `default:` / dataset / trainer sections (FW1). Benchmark mode (no user values) must resolve exactly as in `tests/snapshots/benchmark_specs.json`, saved before the change.
Expected:
- `PASS VGG9 + OTTT, user model.default.scale_after_lif = 3.0: final 3.0 (trainer section says 2.74)`
- `PASS same value written flat: final 3.0`
- `PASS user model.cifar10 / model.ottt section: applies only when that dataset / trainer runs, and wins`
- `PASS user section for another trainer: ignored`
- `PASS user tunable beta over a frozen trainer-section beta: final is the user's block, as written`
- `PASS user trainer and dataset overrides: win over their defaults`
- `PASS every benchmark-mode experiment, with progress bar: identical to the saved snapshot`

### test_report_strict_constructors.py  (`make test-strict-constructors`)
FW2a. Every registered trainer, network (incl. `vgg9`) and loader refuses an argument it doesn't have
(`TypeError` naming it) instead of dropping it, and no signature takes `**kwargs`. Every trainer builds
from the shared contract alone: `network`, `lr`, `batch_size`, and also accepts `seed`. OSTTP's feedback matrices B_l follow `seed` (42 when None, equal to the former `feedback_seed: 42`; checked against values computed at 7d09b9b).
Expected:
- `PASS each trainer, built with an extra key 'not_a_key': TypeError naming the key`
- `PASS each network (incl. vgg9), built with an extra key: TypeError naming the key`
- `PASS signatures of every registered trainer, network, loader: none accepts **kwargs`
- `PASS each trainer, built with network / lr / batch_size only: builds`

### test_report_trial_cleanup.py  (`make test-trial-cleanup`)
FW11. Runs the training-and-evaluation function of `experiment.py` on a minimal FC network with the synthetic loader (CPU): normal, pruned after epoch 1, raising, then three trials in a row. Checks snntorch `SpikingNeuron.instances` is empty after each and that the original exception still propagates.
Expected:
- `PASS neuron list length before -> after, normal trial: after = 0`
- `PASS same, trial pruned after epoch 1: after = 0, TrialPruned still reaches Optuna`
- `PASS same, trial that raises: after = 0, the original exception still propagates`
- `PASS three trials in a row: list length never grows between trials`

### test_report_pinned_versions.py  (`make test-pinned-versions`)
FW12. Checks that snntorch and tonic are pinned to one exact version each, identically in
`requirements.txt`, `pyproject.toml` and the container `.def`; that the installed versions match;
and that a saved run config (`config.yaml`, under `runtime`) records both versions.
Expected:
- `PASS snntorch and tonic in requirements / pyproject / container: one exact version each, the same in all three files`
- `PASS installed versions match the pins`
- `PASS a saved run config contains the snntorch and tonic versions`

### test_report_config_keys.py  (`make test-config-keys`)
FW2b. A misspelt or misplaced key fails when the campaign is built (both entry points), before any job or dataset load. Accepted keys are read from the trainer, network and loader signatures; `runtime`, `optuna` and top-level keys use fixed known sets. All bad keys of the campaign come in one `ConfigError`. Then every shipped config (and all default YAMLs together) is built. A component with `**kwargs` is a developer error. `seed` (and the gone `feedback_seed`) in a trainer, dataset or optuna block is rejected with a pointer to `runtime.seed`; every trainer declares `network`, `lr`, `batch_size`, `seed`.
Expected:
- `trainer key 'lerning_rate'`: ConfigError with experiment, block `trainer`, key, "did you mean `lr`?"
- `model key 'surogate_kind' on vgg9`: ConfigError with "did you mean `surrogate_kind`?"
- `dataset key typo`: ConfigError naming block `dataset`
- `STSF + loss_type, plain and tunable`: ConfigError
- `epochs at the top level`: ConfigError naming the top level
- `three bad keys in two experiments`: one error listing all three
- `TP + vgg9 with global_linear head`: ConfigError naming experiment, `head_type`, value, required `leaky_integrator`, "N9"; with `leaky_integrator` it builds
- `archived tp_vgg9v1_* configs`: ConfigError (N9; their v1 overrides leave `use_tp_pool` false)
- `unknown trainer / network / loader name`: ConfigError naming experiment, block, bad name, closest registered names
- `PASS every shipped config builds (N files checked)`
- `PASS all default YAMLs build together (N specs)`
- `PASS archived configs are not part of the sweep`
