# Tests index

Run everything with `make test`, one report with `make test-<name>`. The command that enters the
environment is the `RUN` variable in the `Makefile` (default `.venv/bin/`; `RUN=` inside an
already-active env; the container command on HPC). All tests are CPU-only and need no download.

## Ticket codes

Entries are labelled with the ticket of the launch-ready spec that they test (`neurotrain-planning/code/alessio/6_launch-ready/spec.md`; D-numbers are its decisions). NET: networks and readout (NET1 integrator head and `logits()`, NET3 RC recurrent bias, NET5 initial firing rate, NET6 heatmap widths). FW: framework protocol (FW3 train/validation/test split, FW4 trial budget and trial 0 = defaults, FW5 search spaces, FW6 batch size per dataset, FW7 Adam for every trainer, FW8 update schedule, FW9 cosine LR and best-validation epoch, FW10 N seeds per final config). DS: dataset loaders. TR: per-trainer algorithm fixes (TR2 E-prop, TR3 OTTT, TR4 TP, TR7 DECOLLE). A letter suffix (NET1b, FW8c) is a sub-step of the ticket. Entries without a code test review fixes.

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

### test_report_config_precedence.py  (`make test-config-precedence`)
Checks that a value the user writes in an experiment config wins over the default model YAML, including its trainer section, whether written flat or under `default:` / dataset / trainer sections (FW1). Benchmark mode (no user values) must resolve as in `tests/snapshots/benchmark_specs.json`, saved before the change and unchanged except that NET1e removed the `out_integrator` key from every FC, RC and Conv model block (the spiking head and the key are gone, so the benchmark resolves without it; the snapshot differs by exactly those 157 entries and nothing else), and that FW6 moved the batch size into each dataset block (dataset `batch_size` added, `runtime.batch_size` default removed) and FW8b dropped the `deferred` (OSTL) and `online_updates` (OTTT) keys from it: those defaults were removed from the trainer YAMLs because the per-batch default is now set by `update_schedule`, so the resolved specs no longer contain them.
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

### test_report_figure.py  (`make test-figure`)
EV1. `src/results_figure.py` builds Fig. 4 and the tables from hand-made run folders (`metrics.json` only, no training). A cell is trainer x model x dataset: mean ± std and seed count n; flagged when mean accuracy is within 5 points (`CHANCE_MARGIN`, stated in the legend) of 1/classes, class count from `datasets.NUM_CLASSES`. Two runs with the same seed in a cell raise `DuplicateSeedError`; two runs of a cell whose `config.yaml` records different conditions (trainer/model/dataset blocks without I/O keys, and epochs) raise `ConditionMismatchError` naming the differing keys (`test_runs_under_different_conditions_never_share_a_cell`: other seed, commit and data folder still share a cell; another `model.neuron` is refused).
Expected:
- `PASS 3 cells, one at chance: heatmap built, the chance cell flagged`
- `PASS cell with 3 seeds: mean ± std and n=3 shown`
- `PASS two runs, same seed, same cell: error naming both folders`
- `PASS record without the new EV2 fields: loads`
- `PASS no README or summary file present: still works`

### test_report_log_optuna.py  (`make test-log-optuna`)
EV2b. Runs two experiments in a row through the campaign runner's inline path (root logging already configured, as the runner does), then a 3-trial Optuna run through `experiment.main`, on a minimal FC network with the synthetic loader (CPU). Checks each run's own `log.txt`, that no log handler leaks between runs, and that the Optuna settings and best params are saved with the run.
Expected:
- `PASS run through the campaign runner: log.txt non-empty, contains the epoch lines`
- `PASS two runs in a row in one process: second log has no lines of the first`
- `PASS short Optuna run (3 trials): experiment folder has the Optuna settings and best params`

### test_report_run_record.py  (`make test-run-record`)
EV2a. A run's `metrics.json` is its full record. Runs the training-and-evaluation function of `experiment.py` for 2 epochs on a minimal FC network with the synthetic loader (CPU), saves and reloads the metrics. Each epoch record has `train_time_s`, `eval_time_s`, `train_peak_memory_mb`, `eval_peak_memory_mb` (training and evaluation timed and measured separately, peak memory reset between phases; null on CPU). The run has `seed`, `elapsed_s`, `git_hash` (also saved in `config.yaml` under `runtime`, next to the library versions); no `.git` gives `"unknown"`. An old file without the new fields loads with them `None`.
Expected:
- `PASS 2-epoch run, epoch records: each has train_time_s, eval_time_s > 0, peak_memory null on CPU`
- `PASS run fields: seed, elapsed_s, git_hash present`
- `PASS run without .git: git_hash = unknown, run completes`
- `PASS old metrics.json without the new fields: loads, new fields empty`

### test_report_update_schedule.py  (`make test-update-schedule`)
FW8a. Every trainer takes `update_schedule` (`batch` or `step`) through the shared contract and counts its optimizer steps in `update_count` (one count = one weight update of the whole network, per time step or per batch); the training loop writes `update_count` and `update_schedule` into `metrics.json`. Unknown values fail at config-check time; a schedule a trainer cannot do fails with its name and the schedule, at config check where the trainer's class says so and at construction otherwise (OSTL, OTTT: `deferred` / `online_updates` are legacy spellings of the schedule; a contradiction fails at construction). Left unset, the setting means `batch` (FW8b gave every per-step trainer `batch`; see `make test-per-batch-default`). Runs BPTT for 2 epochs on the synthetic loader, then one batch (T=5) through every registered trainer; expected step counts are written down from the algorithms.
Expected:
- `PASS BPTT, 2 epochs of N batches: update count = 2N, schedule batch`
- `PASS every trainer in the registry, schedule: nonsense: config error`
- `PASS trainer asked for a schedule it can't do: clear error naming trainer and schedule`
- `PASS count in metrics.json: equals the trainer's count`
- `PASS one batch through each trainer: steps as written down from the algorithms`
- `PASS OSTL deferred / OTTT without online updates: schedule batch, 1 step per batch, step refused`
- `PASS default schedule: every trainer reports batch`

### test_report_per_batch_default.py  (`make test-per-batch-default`)
FW8b. Every trainer left on the default schedule takes one optimizer step per batch (`update_schedule: batch`); `update_schedule: step` keeps the old per-time-step rule where the trainer has one. Under `batch` the gradient estimate is accumulated over the whole sequence (eligibilities still computed forward in time) and one step follows. One row per trainer, run through `experiment._train_and_evaluate` on the synthetic loader (2 epochs of N=3 batches, T=5) and read back from `metrics.json`: default, `batch` and (per-step trainers) `step` on the same seed. STSF, ES-D-RTRL and OSTTP already step once per batch and only have their count confirmed. Rows: eprop, etlp, ostl, ottt, tp, decolle (per-step before FW8b) and stsf, esd_rtrl, osttp (already per batch). ETLP runs with the default `update_rate_hz` (teaching probability 1), so its counts are deterministic.
Expected (one set of lines per trainer, `<t>` = trainer name):
- `PASS <t>: default schedule, 2 epochs of N batches: update count = 2N`
- `PASS <t>: schedule step: update count > 2N` (per-step trainers)
- `PASS <t>: batch vs step on the same seed: both complete, weights change` (per-step trainers)
- `PASS <t>: already one step per batch: explicit batch gives the same count` (STSF, ES-D-RTRL, OSTTP)

### test_report_schedule_check.py  (`make test-schedule-check`)
FW8c (D14). Trains DECOLLE, TP, STSF and ETLP, each with `update_schedule: step` and `batch`, on a tiny synthetic cell (CPU, 2 epochs of N=3 batches, T=5) through `experiment._train_and_evaluate`, and prints the table rule · schedule · test accuracy · update count · wall-clock (the "numbers" panel). STSF already steps once per batch and refuses `step` (FW8a, D13), so its `step` row is printed as unsupported with the refusal and the check is 7 trained rows, not 8; for STSF "update counts differ" becomes "step refused". Accuracy on random synthetic data is chance-level noise; real small cells run later on the lab servers.
Expected:
- `PASS four rules x two schedules: eight rows printed`
- `PASS seven rows trained: schedule recorded, accuracy in [0, 1], wall-clock > 0`
- `PASS DECOLLE, TP, ETLP: update count on step > update count on batch (= 2N)`
- `PASS STSF step: unsupported row (refused, names STSF and step), batch = 2N updates`

### test_report_cache_key.py  (`make test-cache-key`)
DS5 (D10, D11). The disk cache of the four event datasets (DVSGesture, DVS-CIFAR10, NMNIST, SHD) is named by `datasets.event_cache.cache_location` from split, T, binning, resolution, denoise and `PREPROCESSING_VERSION` (bumped whenever the framing code changes). DVS-CIFAR10 caches the whole dataset before splitting (split `all`). Each real loader is run with its tonic class replaced by a tiny synthetic one (events made from the sample index, CPU, no download), reading frames through the test DataLoader. For each loader, an old T-only cache (`train_T4` / `test_T4` / `T4`) is planted on disk with all-ones frames before the run.
Expected:
- `PASS same settings twice: same cache location`
- `PASS each setting changed in turn (split, T, binning, resolution, denoise, version): a different location each time`
- `PASS old T-only location present on disk: not read (new folder built, planted frames not served)`
- `PASS cache on vs cache off, same sample: identical frames (first build and re-read), all four loaders`

### test_report_event_counts.py  (`make test-event-counts`)
DS2a (D3, D4). DVSGesture, DVS-CIFAR10 and NMNIST frames hold raw event counts per pixel and polarity, no clipping, built by one shared helper (`datasets.event_frames`: denoise, then frame). T frames per sample by default; `binning: time_window` + `time_window` (microseconds) in the dataset YAML gives fixed-duration bins. Both settings are part of the cache location; `PREPROCESSING_VERSION` is now 2. Synthetic event streams, CPU, no download; the three loaders run with their tonic class replaced by a tiny synthetic one. The total check is against tonic's own `Denoise`.
Expected:
- `PASS three events at one pixel in one bin -> that cell holds 3`
- `PASS total of a frame stack equals the number of events kept after denoise`
- `PASS default binning: T frames per sample, as today`
- `PASS fixed-delta option: bins of the configured duration`
- `PASS unknown binning value fails with a clear error`
- `PASS counts vs fixed delta: different cache locations`
- `PASS loaders (DVSGesture, DVS-CIFAR10, NMNIST): counts above 1 reach the batch`

### test_report_dvs_resolution.py  (`make test-dvs-resolution`)
DS3 (D6). DVSGesture frames are 32x32 and DVS-CIFAR10 48x48 by default; NMNIST stays 34x34. The `resolution` option of the dataset YAML (int, or [H, W]; 128 = native sensor; larger than the sensor is refused) downsamples events with tonic's `Downsample`, after denoise and before framing, so a coarse pixel holds the sum of its fine pixels' events. The resolution is part of the cache location. Model configs (FC, RC, Conv, VGG9, and the per-experiment VGG9 YAMLs) now take the new input shapes; `tests/snapshots/benchmark_specs.json` was regenerated for exactly those shape changes plus the new `resolution` dataset key. Synthetic 128x128 event streams, CPU, no download; loaders run with their tonic class replaced by a synthetic one. The networks are built from `config/default/models/*.yaml` and fed one time step.
Expected:
- `PASS DVSGesture default -> frames [T, 2, 32, 32]`
- `PASS DVS-CIFAR10 default -> frames [T, 2, 48, 48]`
- `PASS native option -> frames [T, 2, 128, 128]`
- `PASS another size is available (64x64)`
- `PASS total count before vs after downsampling -> equal`
- `PASS FC, RC, Conv, VGG9 built on each new shape -> one forward pass runs`
- `PASS two resolutions -> different cache locations`

### test_report_shd_bins.py  (`make test-shd-bins`)
DS2b (D5). SHD frames hold raw spike counts in fixed bins of `bin_width` (default 10 ms) over `duration` (default 1 s), so T = 100, with no clipping and no per-sample stretching. Crop/pad: the window starts at the recording start (t = 0), spikes after `duration` are dropped and shorter recordings end in empty bins (tonic `ToFrame` with `time_window`, `start_time`, `end_time`; the fixed-window convention of Cramer et al. and SpikingJelly). A T that is not duration ÷ bin width raises `ValueError`. Seam: `SHDLoader` with `_SHDFixed` replaced by synthetic spike trains (hand-written times, CPU, no download). `bin_width` and `duration` are dataset-YAML keys (`config/default/datasets/shd.yaml`, also added to `tests/snapshots/benchmark_specs.json` for the SHD experiments) and part of the cache location.
Expected:
- `PASS 0.5 s sample: 100 bins of 10 ms, the last 50 empty`
- `PASS 1.2 s sample: 100 bins of 10 ms, spikes after 1 s dropped`
- `PASS two spikes on one channel in one bin: that cell holds 2`
- `PASS a spike at 0.25 s in samples of 0.5 s and 1.0 s: same bin in both`
- `PASS T not equal to duration / bin width: fails with a clear error`
- `PASS bin width and duration are part of the cache location`

### test_report_fmnist_rate.py  (`make test-fmnist-rate`)
DS1. F-MNIST rate coding runs on the raw pixel values in [0, 1], like MNIST: no Normalize before the rate encoder (report M7). Seam: `FashionMNISTLoader` and `MNISTLoader` with the torchvision dataset replaced by 11 synthetic constant grey images (values 0, 0.1, ..., 1.0), T = 2000. Direct coding keeps Normalize.
Expected:
- `PASS spike rate per pixel value 0, 0.1, ..., 1.0: rises with the value`
- `PASS value 0 never spikes, value 1 always does`
- `PASS values in between are neither 0 nor 1`
- `PASS direct coding, same image: still normalised, unchanged`
- `PASS MNIST and F-MNIST rate paths, same image: same transform chain`

### test_report_dvscifar10_split.py  (`make test-dvscifar10-split`)
DS4 (D7, D8, D9). The DVS-CIFAR10 split is the committed file `src/datasets/splits/dvscifar10_split.txt` (per class, recordings in numeric index order: indices 0-809 train, 810-899 validation (FW3), 900-999 test, as in SpikingJelly; file names to be verified on the server), not a random split. Seam: `DVSCifar10Loader` with tonic's `CIFAR10DVS` replaced by a fake that lists a folder of 10000 empty recordings (sorted or shuffled) and makes events from each name; the file is also read directly. `train_fraction` no longer exists.
Expected:
- `PASS split file: 8100 train, 900 val, 1000 test, 100 test per class, no overlap`
- `PASS loader built from the file: 8100 train, 900 val, 1000 test`
- `PASS run seeds 42 and 43: identical test set`
- `PASS fake folder listed in shuffled order: identical test set`
- `PASS one recording missing on disk: fails, naming the recording`
- `PASS one recording on disk but not listed: fails, naming the recording`
- `PASS config with train_fraction: fails as an unknown key`

### test_report_test_encoding.py  (`make test-test-encoding`)
DS6. The rate-coded test set has one fixed encoding: sample i is Bernoulli-coded with its own generator seeded `TEST_ENCODING_SEED + i` (`datasets.rate.FixedRateDataset`), independent of the run seed, the global RNG, the epoch and the workers (report D5). Train encoding and order still follow the run seed. Seam: `FashionMNISTLoader` (MNIST, CIFAR-10, SVHN share the helper) with the torchvision dataset replaced by 8 synthetic mid-grey images, T = 50.
Expected:
- `PASS same test sample, two epochs: identical spike tensor`
- `PASS same test sample, after two different amounts of global RNG use: identical`
- `PASS same test sample, run seeds 42 and 43: identical`
- `PASS train sample, run seeds 42 and 43: different`
- `PASS with and without worker processes: identical`

### test_report_validation_split.py  (`make test-validation-split`)
FW3 (D13, D14). Every loader returns `(train, validation, test)`; the validation split is carved from train, per class, with a fixed constant seed (`datasets.validation_split.VALIDATION_SPLIT_SEED`), so it does not depend on the run seed. Size per dataset is the most standard one in the literature, cited in `src/datasets/validation_split.py` (`VALIDATION_POLICY`): MNIST 5,000, CIFAR-10 500 per class, SVHN 400 per class, SHD 20 percent, others 10 percent; DVS-CIFAR10 lists its validation recordings in the split file. An HPO trial evaluates validation each epoch, reports it to the pruner, returns the best one as objective, and never evaluates test (nor runs NeuroBench). Seams: `MNISTLoader` on a 200-train / 56-test MNIST written as idx files in a temp folder (image i has grey level i, so sample ids are read back from the batches); `experiment._train_and_evaluate` with a `FakeTrial` and `experiment.main` with a one-trial Optuna study, both on the synthetic loader with `experiment.evaluate` replaced by a recorder that returns scripted validation accuracies 0.2, 0.6, 0.4 (and 0.99 if test is ever evaluated).
Expected:
- `PASS train / validation / test sample ids: disjoint, train + validation = the 200 train images`
- `PASS validation class counts: stratified (within one sample of 10 percent of each class)`
- `PASS validation ids for seeds 42 and 43: identical`
- `PASS one HPO trial: calls to evaluate on test: 0`
- `PASS values reported to the pruner: validation accuracy, one per epoch`
- `PASS trial objective: best validation accuracy`

### test_report_net1_logits.py  (`make test-net1-logits`)
NET1a (D1, D2, D3). FC, RC and Conv always end in an integrator head with decay `out_beta` (default 1.0); every network has `logits()`, the head's membrane at the final step, `[batch, n_classes]`; `campaign.training_loop.evaluate` predicts from `logits()` only, and an exact tie for the maximum counts as wrong. Seams: the tiny networks from the registry over T = 8 steps; `evaluate` on a one-batch loader (with `logits()` replaced by a fixed tensor to show it is the source); the tie case calls `logits()` directly.
Expected:
- `PASS logits() shape on FC, RC, Conv -> [batch, n_classes]`
- `PASS out_beta = 1, head membrane vs sum of output currents over T -> equal`
- `PASS output spikes over T -> none`
- `PASS network that never spikes, batch where argmax(0) would be right -> accuracy 0 (tie counts as wrong)`
- `PASS evaluate() on FC, RC, Conv -> predicts from logits()`

### test_report_net1_heatmap_trainers.py  (`make test-net1-heatmap-trainers`)
NET1d (D1, D2). OSTL, OSTTP, ETLP, STSF and ES-D-RTRL train and predict on the integrator head: where their output error or output trace read output spikes they read the head's membrane (identity activation, no reset terms), and the training-time prediction is `logits()`. Their algorithm fixes stay as they are. Seams: `experiment._train_and_evaluate` (synthetic loader, 2 epochs, T = 5, tiny FC) with the parameters compared before and after; then one batch through `trainer.train_sample` on frozen weights (restored afterwards) against the network's `logits()`.
Expected:
- `PASS each of the five: trains on the integrator head -> runs, parameters move` (finite)
- `PASS each of the five: train-time prediction vs evaluate(), frozen weights -> identical`

### test_report_configurable_conv.py  (`make test-configurable-conv`)
D11. The Conv network builds its stack from the config (`preset`, or per-block `channels`, `kernel_sizes`, `pool_sizes`, `paddings`); the default stays 12C5-MP2-32C5-MP2-FC (18,500 parameters) and `preset: medium` is 64C3-128C3-MP-256C3-MP-256C3-MP-FC (1,001,152 parameters on 3x32x32). Layers stay visible as `conv{i}` / `pool{i}` / `lif{i}` / `fc` / `lif_out` and in `layers`. Seam: `NETWORK_REGISTRY["conv_snn"]` built from keys, `logits()` after T = 2 steps, and one synthetic batch through BPTT, OTTT, TP and DECOLLE (weights must change).
Expected:
- `PASS default config -> same layers and parameter count as today's 12C5-32C5`
- `PASS medium preset -> 64C3-128C3-MP-256C3-MP-256C3-MP-FC`
- `PASS medium preset, logits() -> [batch, 10]`
- `PASS BPTT, OTTT, TP, DECOLLE, one synthetic batch on the medium preset -> runs`


### test_report_net1_eprop_decolle.py  (`make test-net1-eprop-decolle`)
NET1c (D5, D6). E-prop has no readout of its own: it reads the network's integrator head, κ is the head's `out_beta`, and its prediction is `logits()`; `tau_out` is gone (E-prop needs no head key). DECOLLE's prediction is `logits()` too (the head is its top local readout), so for both the accuracy logged in training equals `evaluate()`; ties give -1 in both (`BaseSNN.predictions`). Seam: `experiment._train_and_evaluate` on the synthetic loader, 2 epochs, T = 5, `out_beta` = 0.8 (far from E-prop's former κ = e^(-1/30)); E-prop's learning signal read from the output-weight gradient (one update at the last step), then both trainers frozen (lr 0) and compared with `evaluate` on one batch.
Expected:
- `PASS E-prop: readout parameters owned by the trainer -> none`
- `PASS E-prop: κ used by the learning signal -> equals the head's out_beta`
- `PASS DECOLLE: prediction vs logits() -> identical`
- `PASS E-prop and DECOLLE: train-time prediction vs evaluate(), frozen weights -> identical`

### test_report_net1_contract.py  (`make test-net1-contract`)
NET1e (D1, D7). Contract: the spiking output layer and the `out_integrator` key are removed; every FC, RC and Conv network ends in the integrator head (`out_beta` stays a network key and passes the strict-config check). A config that still sets `out_integrator` fails at campaign build, naming the key. Outside `src/networks`, nothing reads `spk_rec[-1]` / `spks[-1]` or takes an argmax of a spike count to predict (the trainers' former spike-count fallbacks in OSTL, OSTTP, ETLP and STSF are gone). The trainer sections that only set `out_integrator` (TP, DECOLLE, ES-D-RTRL, E-prop) are removed from the default model YAMLs. VGG9 keeps its own `head_type`; the NeuroBench wrapper is EV3. Seams: campaign build from a YAML (`tmp_campaign`); a text search of `src/` minus `src/networks` (comments ignored); `experiment._train_and_evaluate` on the synthetic loader, 1 epoch, T = 4, over every registered trainer on each of FC, RC, Conv it can be built on (E-prop: RC only; STSF, OSTL, OSTTP, ES-D-RTRL, ETLP: FC and RC).
Expected:
- `PASS config with out_integrator -> fails, naming the key`
- `PASS prediction code outside the networks reading spk_rec[-1] / mem_rec[-1] -> none`
- `PASS every registered trainer on FC/RC/Conv it supports, 1 synthetic epoch -> runs`

### test_report_batch_per_dataset.py  (`make test-batch-per-dataset`)
FW6 (D19). Each dataset YAML sets the batch size used by every trainer: 128 for MNIST, F-MNIST, CIFAR-10, SVHN, NMNIST and SHD; 64 for DVS-CIFAR10; 32 for DVSGesture. A `runtime.batch_size` or dataset-block `batch_size` written by the user still wins. Gradient accumulation is not written. Seam: benchmark-mode campaign build over every trainer, model and dataset, read through `experiment.batch_size_of`; no training.
Expected:
- `PASS mnist: resolved batch size, every trainer -> 128` (same line for fashionmnist, cifar10, svhn, nmnist, shd)
- `PASS dvscifar10: resolved batch size, every trainer -> 64`
- `PASS dvsgesture: resolved batch size, every trainer -> 32`
- `PASS trainer section setting its own batch size -> no longer present`

### test_report_search_spaces.py  (`make test-search-spaces`)
FW5 (D18). The table trainers' search spaces lose the knobs that do nothing: DECOLLE `delta` is fixed at 0.5 (only the boxcar surrogate reads it); E-prop `gamma` is fixed at 0.3 and `lr_layer_norm` is removed (the trainer no longer takes it, so a config that sets it fails the key check); OTTT `loss_lambda` is a linear 0 to 0.5 grid (step 0.05, so 0 = pure cross-entropy is reachable; float blocks now accept `step`). `tests/snapshots/benchmark_specs.json` was regenerated for exactly these changes. Seam: the campaign build for each `config/benchmarking/<trainer>.yaml` and `optuna_opt.suggest_from_cfg` on a real study with a random sampler. No training.
Expected:
- `PASS tunable keys of DECOLLE / E-prop -> no delta, gamma, lr_layer_norm`
- `PASS OTTT loss_lambda, 1000 samples -> 0 reachable`
- `PASS config that sets lr_layer_norm for E-prop -> fails, naming the key`

### test_report_search_spaces.py, ticket 08 amendment
Protocol amendments (spec 8_launch-fixes, ticket 08, D1/D2): every detailed-table trainer (BPTT, DECOLLE, E-prop, OTTT, TP) has the same learning-rate range, log 1e-5 to 1e-1 (TP's was up to 5e-2; its default stays 1e-4), and no `weight_decay` in any search space (it is fixed at 0 by absence). `tests/snapshots/benchmark_specs.json` changed only for TP's `lr.max` (0.05 -> 0.1, 23 entries).

### test_report_heatmap_widths.py  (`make test-heatmap-widths`)
NET6. The heatmap (Experiment E) configs carry the widths decided on 30 Oct (spec D10), the same for every trainer: FC 256 / 800 / 1024-512 / 512 / 1024 / 1024-512 / 512 and RC 256 / 256 / 512 / 256 / 1024 / 512 / 512 (MNIST / F-MNIST / CIFAR10+SVHN / NMNIST / DVSGesture / DVS-CIFAR10 / SHD). Conv and VGG9 unchanged. Changes in `config/default/models`: FC DVSGesture 2048 -> 1024; RC CIFAR10 and SVHN 512-256 -> 512; E-prop's own RC width override (256) removed. Benchmark snapshot `tests/snapshots/benchmark_specs.json` regenerated for these 28 resolved specs (hidden sizes only), because it covers the benchmarking configs. Seam: `from_benchmarking` over every trainer x FC/RC x dataset, hidden sizes read from the resolved spec; no training.
Expected:
- `PASS every heatmap experiment: resolved hidden sizes -> the table above, for every trainer`

### test_report_heatmap_config.py  (`make test-heatmap-config`)
Fig. 4 heatmap rerun (Experiment E, 19 Nov 2026). `config/heatmap.yaml` (10 trainers x FC / RC / Conv x 8 datasets, 10 trials x 20 epochs) resolves to 171 experiments after the compatibility filter; every `conv_snn` cell has `preset: medium` and no `hidden_sizes` (the Conv default is now the medium preset; `tests/snapshots/benchmark_specs.json` regenerated for exactly that added key on the 35 Conv specs); E-prop RC and BPTT RC have the same width. Seam: `from_benchmarking("config/heatmap.yaml")`, no training.
Expected:
- `PASS config/heatmap.yaml -> 171 experiments`
- `PASS every conv_snn cell -> preset medium, no hidden_sizes`

### test_report_heatmap_split.py  (`make test-heatmap-split`)
Fig. 4 heatmap rerun, two-job launch. `config/heatmap_a.yaml` (ottt, osttp, tp: 62 experiments, about 157 h) and `config/heatmap_b.yaml` (the other seven trainers: 109 experiments, about 154 h) differ from `config/heatmap.yaml` only in the trainer list. Every cell is its own Optuna study seeded by `runtime.seed`, so splitting by trainer gives the same results as one command. Seam: `from_benchmarking` on the three configs, resolved specs compared as JSON, no training.
Expected:
- `PASS no experiment in both jobs`
- `PASS a + b -> the 171 experiments of heatmap.yaml, identical specs`

### test_report_tr8_etlp.py  (`make test-tr8-etlp`)
TR8 (heatmap plan, phase 2). ETLP's recurrent eligibility at step t is built from the trace of the spikes up to step t-1 (the recurrent input at t is z^{t-1}); before the fix the trace already held z^t, one step early. The review measured the effect as negligible; this pins the timing. Seam: `ETLPTrainer.train_sample` on a tiny `r_snn` with scripted hidden spikes (one, at t=0) and membrane at threshold, reading the recurrent gradient emitted at each step, CPU.
Expected:
- `PASS t=0: no recurrent gradient (the spike z^0 is not yet a presynaptic input)`
- `PASS t=1: the spike of t=0 appears`
- `PASS t=2: the trace decays by beta`

### test_report_tr5_ostl.py  (`make test-tr5-ostl`)
TR5 (heatmap plan, phase 3). OSTL no longer forces `reset_mechanism` to zero and builds its state Jacobian from the reset the layer really uses (subtract: d; zero: d(1-y), reset detached as in snnTorch). Seam: `OSTLTrainer.train_sample` on a tiny `fc_snn` (hidden + integrator head), the hidden weight update read through `_apply_update`, compared with autograd through the hidden membrane using the same spatial-only learning signal; plus an `r_snn` checked for an unchanged `reset_mechanism`. CPU.
Expected:
- `PASS subtract reset: cosine with autograd >= 0.99`
- `PASS zero reset: cosine with autograd >= 0.99`
- `PASS RLeaky keeps its reset_mechanism`

### test_report_tr6_osttp.py  (`make test-tr6-osttp`)
TR6 (heatmap plan, phase 4). On `r_snn`, OSTTP's recurrent eligibility keeps only the neuron's own H_ii in J_y (diagonal RTRL, no mixing of other neurons' terms through the dense H), its surrogate is taken at `network.pre_reset_mem`, and the output layer on the integrator head is updated without a surrogate. Seam: `OSTTPTrainer.train_sample` on a tiny one-hidden-layer `r_snn` (dense H of norm 0.3, subtract reset), updates read through `_apply_update`; references written in the test from the recorded spikes and membranes (diagonal RTRL by hand for the input and recurrent weights; autograd for the output weights). CPU.
Expected:
- `PASS the hidden layer spikes (the check is not vacuous)`
- `PASS hidden input weights: cosine with diagonal RTRL >= 0.99`, `PASS hidden recurrent weights: cosine with diagonal RTRL >= 0.99`
- `PASS hidden input weights: closer to RTRL at pre-reset psi than at post-reset psi`
- `PASS output weights: non-zero update`, `PASS output weights: cosine with autograd >= 0.99`

### test_report_tr1_esd_rtrl.py  (`make test-tr1-esd-rtrl`)
TR1 (heatmap plan, phase 5). ES-D-RTRL gives every weight a non-zero update on `fc_snn` and `r_snn`: the hidden learning signal is taken at the spikes (r_snn's returned membrane is off the autograd path, so the old signal was None and the RC hidden weights never moved), the surrogate enters once (in eps_f), the synapse gradient is `L^T eps_x` (the presynaptic trace), the integrator head (the last layer of FC, RC and Conv) has D_f = 1 and a trace decaying with `out_beta`, the surrogate sits at the pre-reset membrane on `r_snn` (computed in the trainer's own forward, as the trainer bypasses `network.forward`; the test runs a forward of another batch size first so a stale `network.pre_reset_mem` would crash), and the state Jacobian follows the neuron's reset (subtract: beta; zero: beta(1-z)). Seam: `ESDRTRLTrainer.train_sample` on tiny networks with `use_optimizer=False`, gradients read from `.grad`; the output reference is autograd of the integrator, the hidden reference is BPTT on a copy of the net (cosine and norm ratio reported). CPU.
Expected:
- `PASS ... non-zero update` for every weight of both networks
- `PASS ... output weights: cosine with autograd >= 0.99`
- `PASS ... positive cosine with BPTT` for the hidden and recurrent weights
- `PASS subtract reset: beta for every neuron`, `PASS zero reset: beta (1 - z_prev)`

### test_report_esd_rtrl_conv.py  (`make test-esd-rtrl-conv`)
Heatmap plan, after phase 5. ES-D-RTRL trains a `conv_snn` with any number of blocks: the medium default (4 blocks, the first without pooling) and `preset="small"` (2 pooled blocks). Before, the trainer recognised only a 2-block net with `pool1`/`pool2` and raised "Unsupported network type" on medium. Its forward now follows `ConvSNN.forward` block by block, and a conv weight gradient uses the presynaptic trace `eps_x` (Eq. 6), like the linear layers: the learning signal goes back through the step's pool to the conv output and is correlated with `eps_x`. Seam: `ESDRTRLTrainer` on tiny `conv_snn` nets (threshold 0.1 so every block spikes with live surrogates), `use_optimizer=False`, gradients from `.grad`; references are BPTT on a copy of the net (cosine reported) and autograd of the conv -> pool pre-activation with `eps_x` = the instantaneous input. CPU.
Expected:
- `PASS ... N blocks, each spikes` for both presets
- `PASS ... non-zero update` and `PASS ... positive cosine with BPTT` for every conv and fc weight
- `PASS ... trace gradient = autograd` for every conv block, pooled or not (max rel. error 0)

### test_report_initial_firing_rate.py  (`make test-initial-firing-rate`)
NET5 (D9). Before epoch 1, one forward pass over one training batch records the firing rate of each hidden layer (output layer left out) in `metrics.json` as `initial_firing_rate`; the initialisation is unchanged, and the pass restores the global RNG, the loader's shuffling generator and the neuron state. Seam: `experiment._train_and_evaluate` on a tiny FC network (two hidden layers) with the synthetic loader, read back through `metrics.json`; the "without" run replaces the measurement by a no-op.
Expected:
- `PASS metrics.json initial_firing_rate: one value per hidden layer, in [0, 1]`
- `PASS silent network (threshold very high): 0 for every layer`
- `PASS training result with and without the measurement, same seed: identical`

### test_report_adam.py  (`make test-adam`)
FW7 (D20). Every trainer defaults to Adam and changes its parameters only through `optimizer.step()`. Seam: `experiment._train_and_evaluate` on synthetic data (2 epochs of 3 batches, T = 5) for each of the ten trainers built from its default trainer YAML; a global optimizer pre/post-step hook compares every trainer parameter between steps. The hand-written SGD of OSTL, ETLP and STSF is still reachable with `use_optimizer: false`; OTTT's SGD with momentum 0.9 with `optimizer: sgd`. DECOLLE had no optimizer (hand-written SGD): it now writes its local gradients into `p.grad` and steps Adam, one group per layer so `lr_scale_per_layer` still works.
`tests/snapshots/benchmark_specs.json` was regenerated for the changed defaults, and only for them: `use_optimizer` true for OSTL, ETLP, STSF; the new OTTT key `optimizer: adam`; OTTT `lr` default 0.1 -> 1e-3 with range 1e-5..1e-1 (was 1e-4..5e-1), because 0.1 was the SGD value and is far too large for Adam (1e-3 is the OTTT paper's Adam value for DVSGesture).
Expected:
- `PASS <trainer>: default optimizer is Adam` (bptt, decolle, eprop, esd_rtrl, etlp, ostl, osttp, ottt, stsf, tp)
- `PASS <trainer>: parameters change only through optimizer.step()` (same ten)
- `PASS OTTT with optimizer: sgd in the config: SGD with momentum, as before`
- `PASS OSTL with use_optimizer: false: hand-written SGD, no optimizer, weights still move`

### test_report_trial_budget.py  (`make test-trial-budget`)
FW4 (D17). The trial count comes from `optuna.n_trials` (table: 40, same for every trainer), TPE uses `optuna.n_startup_trials` (default 10), trial 0 of a new study is enqueued with each tunable's default `value`, and the MedianPruner warm-up is configurable (`pruner: {type: median, n_warmup_steps: N}`; a bare `median` warms up for 10 epochs). Seam: `build_campaign` and `experiment.main` for a 6-trial synthetic study on a minimal FC network; the sampler and pruner are read from the study that `run_study` returns.
Expected:
- `PASS trial 0 parameters → equal to the defaults`
- `PASS later trials → not all equal to the defaults`
- `PASS study trial count → the configured number (6)`
- `PASS TPE n_startup_trials → 10`
- `PASS pruner warm-up → as configured (10)`

### test_report_recurrent_bias.py  (`make test-recurrent-bias`)
NET3 (D8). The recurrent Linear inside each RLeaky of the RC network has `bias=False`, like the input and output Linears, so no hidden neuron fires with zero input at initialisation. Seam: `NETWORK_REGISTRY["r_snn"]`, tiny RC built fresh, zero input, T = 20, CPU.
Expected:
- `PASS recurrent Linear bias → None`
- `PASS hidden spikes over T with zero input, fresh network → 0`

### test_report_parallel_optuna.py  (`make test-parallel-optuna`)
Ticket 16 (D22). Several processes join one Optuna study by name through a journal file storage (`storage: journal:<path>`); `n_trials` is the study total and each worker stops when the shared study holds that many trials; the defaults trial is enqueued once (marker file next to the journal). SQLite stays the default for single-process runs. Seam: `campaign.optuna_opt.run_study` called by two local worker processes on a temp journal file, synthetic objective, no training.
Expected:
- `PASS two workers, 4-trial study: 4 distinct trials, none lost or duplicated`
- `PASS trial 0 = defaults with two workers: enqueued once`

### test_report_sampler_and_pruner.py  (`make test-sampler-and-pruner`)
Ticket 04 (D8, D9). Workers sharing a journal get no fixed TPE seed and `constant_liar` on, so each draws its own proposals; single-process runs keep their seed. The pruner config accepts `type: percentile` (percentile, n_warmup_steps, n_startup_trials passed through to Optuna; with `direction: maximize`, percentile 75 cuts the bottom quarter). Seams: `campaign.optuna_opt.run_study` with 8 real worker processes on a temp journal (synthetic objective, TPE, CPU); `run_study` twice on default storage with a fixed seed against a plain Optuna TPE study with that seed; `_build_pruner` driven by scripted trials reporting epoch by epoch.
Expected:
- `PASS 8 workers, 40-trial study: no two trials share a full parameter set`
- `PASS trial 0: the defaults, once`
- `PASS single process, same seed twice: same proposals as before this ticket`
- `PASS pruner: percentile 75, warm-up 15, 10 start-up trials: builds with those values`
- `PASS scripted trial in the bottom quarter at epoch 14, then 15: kept, then pruned`
- `PASS scripted trial above the bottom quarter at epoch 15: kept`

### test_report_net1_trainers.py  (`make test-net1-trainers`)
NET1b (D2, D4, D7). BPTT, OTTT and TP take their training-time prediction from `network.logits()` (ties count as wrong, same rule as `evaluate()`), so the accuracy they log equals the evaluated one. BPTT has no spike-count loss path (loss = last-step CE on the head); OTTT keeps its per-step loss; TP no longer checks for an integrator flag. Seam: `experiment._train_and_evaluate` on a synthetic loader with train batches = test batches, 1 epoch, T = 5, lr = 0 (frozen weights) for the prediction and loss checks, lr = 1e-2 for the movement check; read back through `metrics.json`, the trainer's per-batch (loss, pred), and an independent forward of the same net.
Expected:
- `PASS bptt, ottt, tp: predictions during training vs evaluate() on the same batches, frozen weights -> identical`
- `PASS bptt, ottt, tp: loss timing (last step / every step) -> unchanged`
- `PASS bptt, ottt: same predictions with a spiking head -> identical (read from logits())`
- `PASS bptt, ottt, tp: training moves the parameters -> yes`

### test_report_cosine_best_val.py  (`make test-cosine-best-val`)
FW9 (D15, D16). Cosine LR over the run's epochs (no warm-up, `runtime.lr_schedule`: `cosine` default or `constant`); the best-validation epoch is tracked (`runtime.select_best_epoch`, default true, else the last epoch), its weights saved to `best_weights.pt` in the run folder, and a final run evaluates test once at the end on those weights. `metrics.json` gains `best_epoch`, `best_weights_path` and a per-epoch `lr`; per-epoch `test_accuracy` is gone. An HPO trial has `test_accuracy` None and saves no weights; `results_figure.load_runs` skips records without a test number. Seam: `experiment._train_and_evaluate`, synthetic loader, BPTT, 4 epochs, CPU, `experiment.evaluate` wrapped by a recorder.
Expected:
- `PASS LR per epoch -> follows the cosine, ends near 0`
- `PASS metrics.json best_epoch -> the epoch with the highest validation accuracy`
- `PASS saved weights reloaded -> same validation accuracy as recorded`
- `PASS final run: test evaluations -> exactly 1, on the best-validation weights`
- `PASS schedule and selection switched off -> constant LR, last epoch reported`
- `PASS HPO trial: test_accuracy None, best_epoch recorded, no weights file`
- `PASS results_figure: record without a test number skipped, the other kept`

### test_report_tr2_eprop.py  (`make test-tr2-eprop`)
TR2 (D23). E-prop computes exact (symmetric) e-prop: α and v_th are the network's hidden-layer decay and threshold (the `dt`, `tau_mem` and `threshold` trainer keys are gone, so are the three keys in `config/default/trainers/eprop.yaml` and in `tests/snapshots/benchmark_specs.json`), κ is the head's `out_beta` (NET1c), and the pseudo-derivative is taken at the pre-reset membrane, which `RSNN` now exposes as `pre_reset_mem[i]` (NET2; subtract reset only). Seam: `EpropTrainer.train_sample` on a tiny RC (40 -> 30 -> 5, integrator head, T = 20, batch 16) with one optimizer step per batch; the gradient handed to the optimizer is compared, per weight matrix, with the autograd reference of `code-review-v2-scripts/trainers_b/eprop_vs_bptt.py` (`manual_ref`, recurrent spike path cut, reset detached) on two networks, (decay, v_th) = (0.9, 1.0) and (0.95, 0.5), far from the paper's. The pre-reset membrane is recomputed from the weights and the previous state. Before the fix the same script gave cosine 0.64 to 0.83 on W_in and W_rec.
Expected:
- `PASS E-prop gradient vs exact e-prop, cosine per weight matrix -> 1.000`
- `PASS α and v_th used by the trainer -> the network's`
- `PASS RC membrane exposed -> pre-reset`

### test_report_tr3_ottt.py  (`make test-tr3-ottt`)
TR3 (D24). Tiny FC and RC (beta 0.8), synthetic spike input, CPU. OTTT's trace decay is the network's beta (the FC, RC and Conv networks now expose `beta`; a network without it is refused, no silent 0.5). The gradient the trainer hands to the optimizer (captured by an lr = 0 optimizer) is compared with OTTT's formula computed from plain autograd and explicit presynaptic traces, the first synapse included. A NaN injected into a gradient raises `FloatingPointError` before any step; the `sanitize_grads` option (which zeroed NaN) is removed from the trainer, its YAMLs and the benchmark snapshot.
Expected:
- `PASS trace decay -> equals beta (FC and RC)`
- `PASS gradient vs OTTT's formula, first layer included -> match (FC and RC)`
- `PASS injected NaN in a gradient -> raises, not zeroed, no step taken`
- `PASS network without beta -> no silent default decay`

### test_report_tp_gradient_sum.py  (`make test-tp-gradient-sum`)
Launch-fixes ticket 01 (TP, D4). Under the production Adam path, TP's per-batch update uses the gradient summed over all timesteps, for hidden, recurrent, S (target propagator) and output weights, and the manual output update keeps no temporal graph. Seam: `TPTrainer.train_sample` in default grad mode on a tiny FC, RC and Conv, T=5, with the trainer's own real Adam; a spy wraps `optimizer.step` and records each group's `.grad`. The expected gradient is the sum of per-timestep contributions read from a per-step-schedule run (spy without the real step, so weights stay put), plus a hand-written derivation (Eq 11-15, target path through the network's own neuron rule, R~_0 on RC) for FC and RC. Before the fix the gradient cleared at every timestep, so only the last one reached Adam.
Expected:
- `PASS gradient at step vs independent sum of per-timestep contributions, each parameter group → cosine 1.000 and same norm, on FC, RC and Conv`
- `PASS optimizer steps in one batch, batch schedule → 1`
- `PASS output-weight gradient handed to Adam → no grad_fn`
- `PASS per-step schedule → one step per timestep, gradients not summed across steps`
- `PASS loss after ~50 steps on one batch → falls`

### test_report_tr4_tp.py  (`make test-tr4-tp`)
Checks the TP fixes of TR4 on a tiny RC and a tiny FC with synthetic input: the target path carries the recurrent term on RC, and the output-layer update uses the undecayed trace. Since the TP investigation (10 Nov, planning `9_tp-investigation/`) the target path runs the network's own neurons (decay, threshold, reset, surrogate; no trainer `alpha`/`vth`/`surrogate_scale`), and on RC block 0 uses the target propagator's own recurrent matrix R~_0 (the reference's `target_propagator.rc`), trained with S; the student's W_rec gets no target-path gradient. Expected gradients come from an independent hand-written derivation in the test (Eq 1, 2, 11-15 with autograd and snnTorch's RLeaky reset rule for the RC, gradients for input W, W_rec, S and R~_0; the delta rule with a plain running sum for the FC). Each check also verifies that the old variant (no recurrent term, beta-decayed trace) gives a different gradient, so the match is meaningful. The VGG9 head and post-spike `Scale` stay Heatmap-only.
Expected:
- `PASS RC update vs TP's formula with the recurrent term → match`
- `PASS output update trace → the paper's (not decayed)`

### test_report_tr7_decolle.py  (`make test-tr7-decolle`)
Ticket 22 (D26). DECOLLE's Conv local readouts read the whole pooled feature map (`G` is `[n_classes, C*H*W]`, no global average pooling), and the local gradient of a Conv layer goes back through its pooling layer (the old nearest-neighbour interpolation patch is gone). Seam: `TRAINER_REGISTRY["decolle"]` on `conv_snn` (tiny 3C3-MP2-4C3-MP2 on 1x12x12, then the medium preset), synthetic input, T = 1, CPU; the gradient is the `.grad` handed to the optimizer, compared with an independent autograd of each layer's local loss.
Expected:
- `PASS local readout input size per Conv layer → the full pooled feature map, not channels only`
- `PASS local gradient through a pooling layer vs autograd → match`

### test_report_decolle_pool_switches.py  (`make test-decolle-pool-switches`)
Launch fixes ticket 03 (D6). On a pooled Conv block DECOLLE takes its pooling switches from the current of the timestep (the one that went through the pool) and applies them to the filtered trace; before, they came from the trace, so credit could return to a position the forward pool did not select. Still an approximation (an exact local derivative would need the history of switches), stated in the code comments. Seam: `TRAINER_REGISTRY["decolle"]` on `conv_snn`, `train_sample` with its own Adam; a spy reads the modulation map handed to the Conv update and the `.grad` reaching the optimizer. Sample: 1x1 conv (weight 1), one 2x2 pool window, inputs `[2,0]` then `[0,1]`, beta 0.9 (trace after step 2 by hand `[1.8, 1]`, current `[0, 1]`), CPU; then T=1 tiny Conv, medium Conv at T=6, and 50 steps on one batch.
Expected:
- `PASS position chosen at timestep 2 → position 1, the one the forward pool selected`
- `PASS modulation sent back at timestep 2 → reaches position 1 only`
- `PASS T=1 → same update as the existing autograd comparison`
- `PASS medium Conv at T=6, one training step → runs, gradients finite`
- `PASS loss after ~50 steps on one batch → falls`

### test_report_seed_loop.py  (`make test-seed-loop`)
FW10 (D21). A final run (non-HPO spec with `runtime.n_seeds = N`) trains seeds 0 .. N-1 of the config, each in its own folder `seed_<s>/` (config.yaml, metrics.json, best weights), then writes `summary.json` with the mean and sample std of every numeric per-run number (test accuracy included: this is where an HPO-selected config gets its test number, since study metrics have none). The summary is not named `metrics.json`, so `results_figure` reads the seed folders as the runs. Seam: `experiment._main`, real `MNISTLoader` on a tiny MNIST in a temp folder, BPTT, FC, 2 epochs, N = 3, CPU; a wrapper on the registry entry records the seed and the validation / test ids.
Expected:
- `PASS output folders -> 3, one per seed`
- `PASS summary -> mean ± std matching the three metrics.json`
- `PASS seeds 0, 1, 2 give different train order / same validation and test sets -> yes`
- `PASS summary -> carries the test number`

### test_report_optuna_robust.py  (`make test-optuna-robust`)
Review fixes on the journal path. Trial 0 = defaults is decided by looking at the study (`skip_if_exists` under an advisory lock), not by a marker file; the budget counts only finished trials, so a stale RUNNING trial of a crashed worker does not end the study short. Seam: `run_study` with `journal:` storage, synthetic objective.
Expected:
- `PASS stale RUNNING trial: 3 finished trials still reached`
- `PASS re-run of the same journal: defaults enqueued once`
- `PASS re-run reaches the larger budget (4 trials)`
- `PASS no .defaults marker file`

### test_report_cosine_coverage.py  (`make test-cosine-coverage`)
For each of the ten trainers built from the default trainer YAML, `experiment`'s cosine schedule steps every torch optimizer alive after the run (found independently with the garbage collector), or the trainer has none and a warning was logged.
Expected:
- `PASS <trainer>: every optimizer is scheduled, or none exists and experiment warned` (ten lines)

### test_report_tr4_tp.py, addition
`test_tp_rejects_decaying_output_head`: `TPTrainer` raises `ValueError` mentioning `out_beta` when the network head has `out_beta != 1` (the output trace is the exact CE gradient only for a pure running sum).

### test_report_runner_results.py  (`make test-runner-results`)
Ticket 06 (D16, D21). The campaign runner goes through every cell, then exits non-zero if any failed (the log and the final report name them; no status file). A final-run cell (`runtime.n_seeds`) counts as a pass when its `summary.json` and every seed folder's `metrics.json` exist, and gets one row in the campaign summary (mean of each summarised number, std as `<name>_std`); a missing seed folder makes it a failure. Seam: `run_exp_campaign.py` as a process (real argv, custom-mode YAML) with a stubbed training step that writes the files a real run leaves, CPU.
Expected:
- `PASS two cells, both pass -> exit 0`
- `PASS first cell raises, second passes -> second still runs, exit non-zero, log names the first`
- `PASS five-seed cell -> counted as a pass, one row in the campaign summary`
- `PASS five-seed cell with a missing seed folder -> counted as failed, exit non-zero`
- `PASS HPO cell -> behaves as before`

### test_report_eprop_no_autograd.py  (`make test-eprop-no-autograd`)
E-prop's manual update runs without autograd when called the way the campaign calls it (default grad mode, no outer `no_grad`); before, the graph of every step was retained (about 8 GB against 250 MB at T=100, 512 units, B=32) and SHD would not fit. Seam: `EpropTrainer.train_sample` on a small RC (40 -> 30 -> 5, integrator head, batch 16) with the default Adam; a spy on `optimizer.step` records the gradients handed to it, compared with the same batch run under an outer `no_grad`. Memory is the bytes autograd saves for backward in one step, via `saved_tensors_hooks`, at T=25 and T=100. The fix is `@torch.no_grad()` on `EpropTrainer._train_recurrent_online`; gradients are unchanged, so `make test-tr2-eprop` still validates the numbers.
Expected:
- `PASS gradients handed to the optimizer -> requires_grad false, no grad_fn`
- `PASS gradients vs the same batch under an outer no_grad -> identical`
- `PASS tensors kept per training step at T=25 vs T=100 -> no growth with T`
- `PASS loss after ~50 steps on one batch -> falls`

### test_report_failed_trials.py  (`make test-failed-trials`)
Ticket 05 (D10, D11). In `run_study`, a numerical divergence (`FloatingPointError`, what OTTT raises) is recorded as a FAIL trial that counts toward the budget and the worker carries on; any other exception (e.g. out of memory) still stops the worker and reaches the caller. A study that already holds its budget runs no trial when reopened; one below it runs only the remainder. Seam: `run_study` on a temp journal with a synthetic objective that counts its calls; the trial table is `optuna/trials.csv`.
Expected:
- `PASS objective raises the divergence error on call 3 of 10 -> 10 calls, one FAIL, study finishes`
- `PASS objective raises a generic RuntimeError -> worker stops, the error reaches the caller`
- `PASS reopen a study at its budget -> zero objective calls`
- `PASS reopen a study below its budget -> runs only the remainder`
- `PASS trial counts by state -> COMPLETE, PRUNED and FAIL listed in the trial table`

### test_report_trainer_state.py  (`make test-trainer-state`)
Ticket 07 (D22). Whenever a run saves its best-validation weights it also writes `best_trainer_state.pt` beside `best_weights.pt` with that epoch's trainer state: TP's learned S, DECOLLE's fixed G and H (`checkpoint_state()` on the trainer; `trainers.base_trainer.load_trainer_state(trainer, weights_path)` reads it back). The weights file is unchanged, trainers with no such state write nothing, optimizer state is not saved. Seam: `experiment._train_and_evaluate` on a tiny FC (TP, BPTT) and Conv (DECOLLE), two epochs with epoch 1 made the best by a wrapped `evaluate`, which also records the trainer's state at each epoch. A fresh Python process rebuilds a differently initialised trainer, loads weights and state, and runs one fixed batch against an in-process reference built from the recorded epoch-1 copies; spies on TP's target-path spikes, DECOLLE's local readouts and the gradients reaching `optimizer.step`. CPU, a few seconds.
Expected:
- `PASS TP S from the file -> equals S at epoch 1, not at the last epoch`
- `PASS DECOLLE G and H from the file -> equal the trainer's`
- `PASS reload in a fresh process, same batch -> same TP target trajectory, loss and gradients; same DECOLLE local readouts`
- `PASS network validation predictions after reload -> unchanged`
- `PASS BPTT run -> no extra file, weights file as before`
- `PASS weights file of TP and DECOLLE -> still the network state dict only`

### test_report_table_manifests.py  (`make test-table-manifests`)
Ticket 09 (D12). The five custom-mode manifests `config/table/{bptt,ottt,tp,decolle,eprop}_hpo.yaml` hold exactly the 24 cells of the detailed table (6/6/6/3/3 by trainer; TP runs the same six cells as BPTT and OTTT, DECOLLE the FC and two Conv cells, E-prop the three RC cells): widths (FC 800; RC 256 / 1024 / 512), medium Conv preset, T and batch from the dataset YAMLs, 40 trials x 30 epochs, TPE with 10 start-up trials, percentile pruner (75, warm-up 15, 10 start-up trials), cosine, best-validation selection, `neurobench: false`, a journal per cell. Seam: `campaign.campaign_builder.from_custom` (the framework's own config code) on the real files and on wrong copies; the expected table is written out in the test.
Expected:
- `PASS all five manifests: 24 cells, no duplicates`
- `PASS cells by trainer 6/6/6/3/3 (bptt, ottt, tp, decolle, eprop)`
- `PASS each cell's width, preset, T, batch, trials, epochs and pruner as in the table`
- `PASS extra cell: fails and names it`
- `PASS wrong budget (20 epochs): fails and names it`
- `PASS small Conv: fails and names the preset`
- `PASS missing cell: fails and names it`
- `PASS wrong pruner percentile: fails`
- `PASS wrong width: fails`

### test_report_shd_targets.py  (`make test-shd-targets`)
Found when the image first loaded SHD on Legion (tonic 1.6.0). tonic's `Dataset.__init__` assigns `self.targets = []`, and the loader's read-only `targets` property made `_SHDFixed(...)` raise `AttributeError`; no other test builds the real tonic class. The property now has a setter that ignores the assignment (labels always come from the HDF5 file). Seam: `_SHDFixed` on a tiny HDF5 file standing in for SHD, no download, CPU.
Expected:
- `PASS _SHDFixed(save_to, train=True) on tonic's real base class -> builds, no AttributeError`
- `PASS targets -> the labels of the file`

### test_report_alif.py  (`make test-alif`)
Neuron-types plan, phase 1. The adaptive neurons `ALIF` and `RALIF` (`src/networks/neurons.py`, Bellec et al. 2020 Eqs. 8–10): with `beta_a = 0` they give exactly the spikes, membrane and gradients of snnTorch's `Leaky` / `RLeaky` as `conv_snn` / `r_snn` build them; with adaptation the threshold rises by `beta_a` after a spike and decays by `rho`; `RALIF.pre_reset_mem` is the membrane before the reset. Seam: the neuron classes, CPU.
Expected:
- `PASS spikes equal at every step (torch.equal)` and `PASS membrane equal at every step (torch.equal)` (ALIF vs Leaky, RALIF vs RLeaky)
- `PASS input gradients equal` (both), `PASS recurrent weight gradients equal` (RALIF)
- `PASS A_t equals v_th + beta_a * b_t from the hand recursion (1e-6)`, `PASS A rises by beta_a on the step after the spike`, `PASS A - v_th decays by rho per silent step (1e-6)`, `PASS firing rate with beta_a = 1.0 is lower than with beta_a = 0`
- `PASS where a neuron spiked, pre_reset_mem >= adaptive_threshold (1e-6)`, `PASS pre_reset_mem - mem == (spk - reset) * adaptive_threshold (1e-6)`

### test_report_neuron_swap_nets.py  (`make test-neuron-swap-nets`)
Neuron-types plan, phase 2. `r_snn_swap` and `conv_snn_swap` are copies of `r_snn` and `conv_snn` with the hidden neuron as a setting (`neuron`, plus `alpha`, `tau_a`, `beta_a`). With `neuron="lif"` they must be the originals bit for bit; every other neuron builds and steps; wrong or missing neuron arguments raise. RSynaptic runs with `reset_delay=True` because snnTorch 0.9.4 raises `TypeError` with `reset_delay=False` (its reset block reads unset locals); the dynamics are the same. Seam: `NETWORK_REGISTRY`, tiny networks (RC in 20, hidden [8]; Conv in (2,16,16), preset small), random binary input, T = 15, CPU.
Expected:
- `PASS <rc|conv>: state_dict keys match exactly`
- `PASS <rc|conv>: spk_rec, mem_rec, pre_reset_mem, logits equal (torch.equal)`, `PASS <rc|conv>: weight gradients equal after one BPTT backward`, `PASS <rc|conv>: the hidden layers spike (the check is not vacuous)`
- `PASS <net>/<neuron>: same output shapes as lif`, `hidden spikes for a strong input`, `reset() zeroes all state` (ralif, rsynaptic, alif, synaptic, alpha)
- `PASS <bad arguments> -> ValueError` (unknown neuron, missing `tau_a`/`alpha`, an argument the neuron does not use, alpha not above beta)

### test_report_neuron_swap_trainers.py  (`make test-neuron-swap-trainers`)
Neuron-types plan, phase 3. The trainers run unchanged on the swap networks: BPTT and OTTT on every (network, neuron) pair, E-prop on the RC pairs, DECOLLE on the Conv pairs (its layer type check now also accepts `Synaptic`, `Alpha`, `ALIF`). TP is written for LIF neurons and refuses every other one at construction (`ValueError: TP is written for LIF neurons; got <class>`). Weights are scaled x3 because a tiny random Alpha network is silent. Seam: `TRAINER_REGISTRY[...]` on tiny swap networks, `train_sample` twice on random binary data, T = 10, batch 4, CPU.
Expected:
- `PASS <trainer> on <net>/<neuron>: two train_sample calls, finite loss, a weight changed` (15 pairs)
- `PASS tp on <net>/<neuron> -> ValueError naming <neuron class>` (5 pairs)

### test_report_eprop_alif.py  (`make test-eprop-alif`)
Neuron-types plan, phase 4. E-prop uses the paper's equations for the adaptive neuron (Bellec et al. 2020, Eqs. 24–25, `alif_eligibility_step`, pseudo-derivative at A_t). With `beta_a = 0` an E-prop update on `r_snn_swap`/`ralif` equals the LIF update on `r_snn` bit for bit; on a hand-built ALIF neuron the eligibility trace equals autograd's dz/dW at every step. Seam: `EpropTrainer.train_sample` and `alif_eligibility_step`, CPU.
Expected:
- `PASS input, recurrent and output weights equal after one update (torch.equal)`, `PASS the hidden layer fires (the check is not vacuous)`
- `PASS e_ji from alif_eligibility_step equals d z_t / d W at every step (1e-6)`, `PASS the neuron spikes and e differs from the LIF form ψ·ε_v`, `PASS some e_ji is nonzero`

### test_report_b8_pre_reset.py  (`make test-b8-pre-reset`)
B8 (heatmap plan, phase 3b). On `r_snn`, ETLP's psi and OSTL's h' are evaluated at `network.pre_reset_mem[l]` (the membrane before this step's reset), not at the post-reset `mem_rec[l]`; `fc_snn` already returns the pre-reset membrane and is unchanged. Seam: `ETLPTrainer.train_sample` and `OSTLTrainer.train_sample` on a tiny one-hidden-layer `r_snn` with a strong input; the membrane given to `_surrogate` (ETLP) and the h' passed to the next step's `_compute_jacobian` (OSTL) are compared with both membranes. CPU.
Expected:
- `PASS the hidden layer spikes (the check is not vacuous)`
- `PASS ETLP psi is taken at pre_reset_mem`, `PASS ETLP: pre_reset_mem differs from mem_rec for spiking neurons`
- `PASS OSTL h' is taken at pre_reset_mem`, `PASS OSTL h' differs from the one at mem_rec for spiking neurons`
- `PASS fc_snn: ETLP still uses mem_rec`, `PASS fc_snn: OSTL still uses mem_rec`

### test_report_tess.py  (`make test-tess`)
TESS trainer (`src/trainers/tess_trainer.py`, Apolinario, Roy, Frenkel, IJCNN 2025). Every layer learns from its own local loss: a fixed square-wave projection B_l of the layer's spikes, cross-entropy on that, then the update from the presynaptic and postsynaptic traces (paper Eqs. 5-12); the output head is a plain integrator with the exact CE error. One Adam, `batch` schedule only, Leaky neurons only, feed-forward networks only (FC, Conv, VGG9). Seam: `TRAINER_REGISTRY["tess"]` on tiny networks (fc_snn 20-32-32-4, conv_snn small on 1x16x16, an 8-channel VGG9 with each head type), one fixed batch of class-dependent Bernoulli spikes (B = 16, T = 8), 30 calls of `train_sample` at lr 1e-2; `last_local_losses` is the mean local CE of each hidden layer, then the head, in the last call. CPU, about 10 s. The VGG9 test network uses `conv_gain=3.0`: at the default gain its deep blocks never fire.
Expected:
- `PASS B has shape (classes, layer width) = (4, 32)`, `PASS every entry of B is -1/32, 0 or +1/32`, `PASS two trainer builds give the identical B`
- `PASS <layer>: local loss goes down (a -> b)` (fc: hidden 1, hidden 2, head; conv: conv 1, conv 2, head; VGG9, both heads: conv 1 to conv 8, head), `PASS update_count == 30`
- `PASS update_schedule=step -> ValueError`, `PASS recurrent net -> ValueError saying feed-forward`, `PASS Synaptic neuron -> ValueError naming Synaptic`, `PASS burn_in >= T -> ValueError`
- `PASS NaN weight -> FloatingPointError, no optimizer step`
- `PASS conv1.weight, conv2.weight, fc.weight changed and finite`

### test_report_eprop_ff.py  (`make test-eprop-ff`)
E-prop on feed-forward FC networks (plan 12, phase 2). `eprop_ff` applies the paper's LIF eligibility (Eqs. 22-23, 28) to each hidden layer of an `FCSNN`, with symmetric feedback on the last hidden layer and a fixed random matrix on the earlier ones; `EpropTrainer` is untouched and still refuses FC. Seam: `EpropFFTrainer.train_sample`, CPU. One hidden layer (40 -> 30 -> 5, integrator head, T = 20, batch 16, (decay, v_th) = (0.9, 1.0) and (0.95, 0.5)): the gradient handed to the optimizer equals an autograd unroll (triangular pseudo-derivative, reset detached, snnTorch Leaky's delayed reset, summed per-step CE). Two hidden layers (40 -> 16 -> 16 -> 5, default Adam): two `train_sample` calls. Phase 3: `feedback: backprop` on 40 -> 30 -> 20 -> 5 with `out_beta = 0` equals an autograd unroll in which layer 2's membrane leak is cut for the W1 gradient (cosine per matrix); with `out_beta > 0` it is a same-step approximation (~0.99 at 1.0). `random` and `backprop` each train 40 -> 16 -> 16 -> 5; the random matrices stay fixed and are identical under the same seed.
Expected:
- `PASS E-prop FF gradient vs autograd, cosine per weight matrix -> 1.000`, `PASS α and v_th used by the trainer -> the network's`
- `PASS loss -> finite`, `PASS every weight matrix -> changed`, `PASS random feedback matrix -> unchanged, not trainable`
- `PASS original EpropTrainer on FCSNN -> TypeError`

### test_report_eprop_conv.py  (`make test-eprop-conv`)
E-prop on convolutional networks (overnight 18-19 Nov 2026, R1.6). `eprop_conv` gives E-prop's update on a `ConvSNN` by reordering the time sums of Eqs. 22-28: the learning signal is filtered backwards by κ, multiplied by ψ and filtered backwards by α, then there is one conv weight-gradient per step through that step's max-pool switches. `trace: online` is the causal approximation (no κ-filter; presynaptic α-trace through the current switches; accumulated every step). `EpropTrainer` and `EpropFFTrainer` are untouched and still refuse Conv. Seam: `EpropConvTrainer.train_sample`, CPU. Test 1: on a tiny Conv (2, 8, 8) -> 4C3-MP2 -> 6C3-MP2 -> FC 5 (T = 12, batch 4), the exact form (symmetric_last and random feedback) equals the paper's equations run forward in time with one trace per (output neuron, kernel weight), and `online` equals its own step-by-step definition (relative error < 1e-5). Test 2: one block (6C3-MP2) with symmetric feedback equals an autograd unroll (triangular pseudo-derivative, reset detached, per-step CE on the running readout): cosine 1.000. Test 3: two Adam steps change every weight, the random matrix stays fixed, and the original trainers raise `TypeError` on a ConvSNN.

### test_report_preprocessing.py  (`make test-preprocessing`)
Per-dataset preprocessing options (R1.5): `augment` (every loader except SHD, default `false`) and `denoise` (event loaders, microseconds, default 10000 as before, `0` = off). Seam: the loaders with their torchvision / tonic class replaced by tiny synthetic ones (the event fakes of `test_report_cache_key.py`), and `datasets.event_frames.ShiftFlip`. CPU, about 2 s. Static images: augmentation is `RandomCrop(side, padding=4)` (plus `RandomHorizontalFlip` for CIFAR-10 only), placed first in the training transform, in both codings; with `direct_coding: true, augment: true` the pipeline is exactly the one direct coding always used before this option existed. Event frames: one random shift of the whole recording by up to 1/8 of each side, zeros shifted in, plus a left-right flip for DVS-CIFAR10 only (DVS Gesture has left- and right-hand classes).
Expected:
- `PASS <dataset>, <direct|rate> coding: no crop or flip by default`, `PASS <dataset>, <coding>, augment: true -> RandomCrop (+ RandomHorizontalFlip) first, train split only`
- `PASS ShiftFlip(): every output is the input shifted by |dy| <= 2, |dx| <= 3, same for all frames, no flip`, `PASS ShiftFlip(flip=True): flipped and unflipped outputs both occur`
- `PASS <event dataset>, augment: true -> training split wrapped in ShiftFlip`, `PASS <event dataset>, denoise: 0 -> cache folder says dnnone`, `PASS <event dataset>, default: no augmentation`

### test_report_compatibility.py  (`make test-compatibility`)
Compatibility reasons (R1.5, R2.4): an unsupported combination (N/S) says which declared requirement it does not meet, before any training. Net types: the trainer's and dataset's `supported_net_types` against the model's `net_type` (`campaign.compatibility.incompatibility`); benchmarking mode logs each skipped triple with its reason (the `--dry-run` output shows these lines), custom mode refuses the experiment with a `ConfigError`. Neuron models: each trainer declares `NEURONS` (default `("lif",)`; BPTT and OTTT every swap neuron, DECOLLE the conv ones, E-prop `ralif` and `rsynaptic`); `campaign.config_check` and `experiment.py` refuse any other `neuron` of `r_snn_swap` / `conv_snn_swap` with an error naming trainer and neuron (`trainers.base_trainer.neuron_problem`). Seam: `campaign_builder` on small YAMLs and `neuron_problem` on every registered trainer. CPU, about 1 s.
Expected:
- `PASS benchmarking: eprop x conv_snn skipped, reason names eprop's net types and conv`, `PASS benchmarking: decolle x conv_snn x shd skipped because SHD feeds only fc and rec`, `PASS benchmarking: the supported triples are still built`
- `PASS custom: eprop on conv_snn -> ConfigError 'unsupported combination (N/S)' with the reason`
- `PASS every trainer x neuron: declared in NEURONS, or refused naming trainer and neuron`, `PASS the neuron-types table's pairs stay declared`, `PASS every trainer accepts LIF`
- `PASS custom: ostl on r_snn_swap with rsynaptic -> ConfigError naming the neuron`, `PASS custom: eprop on r_snn_swap with ralif -> builds`

### test_report_metrics_pass.py  (`make test-metrics-pass`)
Final measurement pass (R2.6, R1.4; plan 16). Every final run ends with `campaign.metrics_pass.run_metrics_pass` on the best-validation weights, after the test number, written to `metrics.json` as `metrics: {training, inference}`, plus `machine: {hostname, device}`; `runtime.metrics` (default `true`, replaces `runtime.neurobench`) switches it off; HPO trials and pruned runs have no pass. Training: `epochs_to_95`, `time_per_epoch_s`, `peak_memory_mb`, `learning_state_floats_per_sample` (the allocation tracker of plan 17, ported unchanged from `neurotrain-hpc/scripts/measure_metrics.py`; on 29 Nov it gave the same number as the script for bptt, ottt, eprop, decolle, tp, eprop_conv and tess on tiny networks), `device`. Inference: NeuroBench (`campaign.neurobench_eval`) with the four EV3 adaptations (batch-first view, logits readout, hidden layers only, each layer once). Seam: tiny FC / RC / Conv networks with weights scaled to spike, a real time-major `DataLoader`, our own forward hooks for comparison; `experiment._train_and_evaluate` with a registered synthetic dataset. CPU, about 3 s.
Expected:
- `PASS <net>: NeuroBench accuracy == evaluate() accuracy`, `PASS <net>: hidden spike rate == our hooks, readout excluded`, `PASS <fc|rc>: effective ACs per sample == our hooks (each layer counted once)`, `PASS conv_snn: effective ACs per sample within 10% of our hooks (padding counted exactly)`, `PASS <net>: parameter count == the network's`
- `PASS BPTT: learning state doubles when T doubles`, `PASS OTTT and E-prop: learning state independent of T`
- `PASS epochs_to_95: ...`, `PASS the pass leaves every weight unchanged`, `PASS TP after a training step: the pass runs (graph-holding buffers detached before the copy)`, `PASS block has training (...) and inference`
- `PASS final run: metrics block present (pass on by default), NeuroBench accuracy == test_accuracy`, `PASS final run: machine records hostname and device`, `PASS HPO trial: no measurement pass`, `PASS runtime.metrics: false -> no pass`

### test_report_contract_check.py  (`make test-contract-check`)
Contract self-check (R1.5, R2.4): `python3 src/campaign/contract_check.py [--trainer N] [--model N] [--dataset N] [--load]` checks a component against the contract before any experiment: registry entry, base class, default YAML with its declared requirements (`supported_net_types`, `net_type`), explicit constructor arguments (the shared ones included), every default YAML key a constructor argument, `SCHEDULES` with `batch` and `NEURONS` with `lif`; then one `train_sample` on a tiny network of each supported type (trainers), one `forward` step and `logits()` (networks), and with `--load` one batch of each split (datasets, needs the data). Seam: `contract_check.main`, `check_trainer`, `check_model`, `check_dataset`, with broken components registered for the test only. CPU, about 2 s. Known gap: the four NeuroBench loaders (`speechcommands`, `wisdm`, `primatereaching`, `mackeyglass`) are registered without a default YAML, so campaigns cannot use them; the check reports exactly that.
Expected:
- `PASS every registered trainer and network: PASS`, `PASS datasets: only the YAML-less NeuroBench loaders fail`, `PASS their reason: no default YAML`
- `PASS trainer with **kwargs -> named as non-strict`, `PASS trainer whose train_sample returns NaN, counts nothing, learns nothing -> three problems on fc_snn`, `PASS unregistered name -> 'not in TRAINER_REGISTRY'`
- `PASS network whose readout is not [B, num_classes] -> named with both shapes`, `PASS loader without T -> ...`

### test_report_paper_configs.py  (`make test-paper-configs`)
`config/paper/`: the configurations of the paper's experiments (general benchmark Fig. 5, focused benchmark Tables 5-6, neuron models Table 4, E-prop on Conv Table 7), each a search file and a final file with the published winners. Seam: `from_custom` / `from_benchmarking` on every file and on `config/heatmap_{a,b,tess}.yaml`. CPU, about 4 s. That each final cell equals the configuration its archived run recorded was checked once against the archived runs (29 Nov 2026, 227/227 cells, allowing only the I/O keys and the new `augment` / `denoise` keys where they reproduce the old behaviour); this test keeps the files from drifting.
Expected:
- `PASS <experiment>: <n> final cells, the same <n> cells searched` (24, 15, 2), `PASS <experiment>: finals are 5 seeds x 100 epochs, best-validation epoch, no search`, `PASS <experiment>: searches are 40 trials x 30 epochs, journal under logs/paper/<experiment>/`, `PASS <experiment>: the final measurement pass is on`
- `PASS eprop_conv: the causal form of the paper (trace: online) on conv_snn`
- `PASS heatmap: 186 final cells, exactly the cells of heatmap_a + heatmap_b + heatmap_tess`, `PASS heatmap: finals are 3 seeds x 20 epochs, searches 10 trials x 20 epochs`

GPU smoke of the pass (not a pytest): `python3 run_exp_campaign.py --custom config/smoke/metrics_pass.yaml --name metrics_smoke` runs seven published paper cells for 1 epoch. On 29 Nov 2026 (daredevil, RTX A4000, NeuroBench 2.1.0) the learning state equalled paper Table 6 in all six cells it has (SHD RC: BPTT 172,636, OTTT 2,788, E-prop 622,820, TP 5,428; DVS Gesture Conv: BPTT 9,998,347, DECOLLE 370,721 floats per sample), peak GPU memory was within 1-7 MB of the table (measured on an A40), and NeuroBench's accuracy equalled the test accuracy.
