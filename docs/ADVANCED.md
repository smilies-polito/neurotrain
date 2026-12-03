# Advanced Reference

- [Configuration System](#configuration-system)
- [Final Measurement Pass](#final-measurement-pass)
- [Output Structure and Results Generation](#output-structure-and-results-generation)
- [Visualising HPO Results](#visualising-hpo-results)
- [Singularity / Apptainer](#singularity--apptainer)
- [Dependencies](#dependencies)

---

## Configuration System

NeuroTrain has two operating modes, both launched via `run_exp_campaign.py`. Internally, it spawns `experiment.py` once per resolved `ExperimentSpec` — you can also call `experiment.py <spec.json> <output_dir>` directly to debug a single run.

### Benchmarking mode

Declares which trainers, models, and datasets to compare. The campaign builder generates all valid combinations automatically.

```yaml
# config/benchmarking/my_bench.yaml
trainers: [bptt, ostl]   # empty list = all in config/default/trainers/
models:   [fc_snn]
datasets: [MNIST, FashionMNIST]
runtime:
  epochs: 50
  device: cuda
  seed: 42
  metrics: true          # final measurement pass after each final run (the default)
opt: false               # set true to run Optuna for every combination
optuna:
  n_trials: 50
  sampler: tpe
```

```bash
python3 run_exp_campaign.py --benchmarking config/benchmarking/my_bench.yaml --name my_bench
```

### Custom mode

Defines named experiments with explicit overrides. Supports per-experiment Optuna HPO.

```yaml
# config/paper_examples.yaml
my_experiment:
  trainer:
    name: bptt
    lr: 5e-4
  model:
    name: fc_snn
    hidden_sizes: [128]
  dataset:
    name: MNIST
    T: 25
  runtime:
    epochs: 50
    device: cuda

my_tuned_experiment:
  opt: true
  optuna:
    n_trials: 50
  trainer:
    name: stsf
    lr:
      value: 1e-3
      type: float
      min: 1e-5
      max: 1e-1
      log: true
  model:
    name: fc_snn
    beta:
      value: 0.9
      type: float
      min: 0.5
      max: 0.99
  dataset:
    name: FashionMNIST
  runtime:
    epochs: 20
```

```bash
python3 run_exp_campaign.py --custom config/paper_examples.yaml --name my_exp
```

### Tunable parameter blocks

Any scalar in a trainer, model, or dataset config can be made tunable by replacing it with a block:

```yaml
lr:
  value: 1e-3        # used when opt: false
  type: float        # float | int | categorical
  min: 1e-5
  max: 1e-1
  log: true          # log-scale sampling

grad_clip:
  value: 1.0
  type: categorical
  list: [null, 1.0, 5.0]
```

### Model Specialization

Model YAMLs support trainer-specific and dataset-specific sections that are merged on top of the `default` section at runtime. This lets you keep a single model file while varying architecture details per trainer or dataset.

```yaml
# config/default/models/vgg9.yaml
default:
  beta: 0.9
  threshold: 1.0
tp:
  head_type: leaky_integrator  # applied when trainer is "tp"
mnist:
  input_shape: [1, 28, 28]     # applied when dataset is "mnist"
```

The merge order, from lowest to highest priority:

| Priority | Source | Example |
|---|---|---|
| 4 (lowest) | `default` block in model YAML | `default: { beta: 0.9 }` |
| 3 | Dataset-specific section in model YAML | `mnist: { input_shape: ... }` |
| 2 | Trainer-specific section in model YAML | `tp: { head_type: ... }` |
| 1 (highest) | User overrides in experiment file | `model: { beta: 0.95 }` |

Trainer-specific sections override dataset sections, so a trainer can enforce algorithm constraints (e.g. head type) regardless of the dataset. User flat overrides in the experiment file always win over all sections.

---

## Final Measurement Pass

Every final run (not the HPO trials, not pruned runs) ends with one measurement pass on the network selected by validation accuracy, after its single test evaluation. It works on copies of the network and trainer, so it never changes the weights or the reported accuracy. The results are written to `metrics.json` under `metrics` (and flattened into `metrics_*` columns of `summary.csv`); `machine` records the host and the device. Switch it off with `runtime.metrics: false`.

**Training metrics** (`metrics.training`, measured by NeuroTrain on the trainer and network of the run):

| Key | Description |
|---|---|
| `epochs_to_95` | First epoch whose validation accuracy reaches 95% of the run's best |
| `time_per_epoch_s` | Mean training time per epoch (validation excluded) |
| `peak_memory_mb` | Largest peak GPU memory of a training epoch (null on CPU) |
| `learning_state_floats_per_sample` | Values the rule carries from one time step to the next, per sample, beyond what inference carries; parameters, gradients and optimizer state are not counted. Found automatically by tracking every tensor allocation of one training step (`src/campaign/metrics_pass.py`); null if the trainer never reads its input step by step |
| `inference_state_floats_per_sample` | What the network itself carries between steps (subtracted above) |
| `device` | GPU name or `cpu` |

**Inference metrics** (`metrics.inference`, computed with [NeuroBench](https://github.com/NeuroBench/neurobench) on the test set, hidden layers only):

| Key | Description |
|---|---|
| `spike_rate`, `spike_rate_per_layer` | Fraction of hidden neurons that spike per time step |
| `effective_acs` | Accumulates per sample triggered by spikes |
| `effective_macs` | Multiply-accumulates per sample of layers with analog input (nonzero inputs only) |
| `dense_ops` | Operations per sample of a dense input |
| `parameter_count`, `footprint_bytes` | Size of the trained network (parameters and buffers) |
| `neurobench_accuracy` | NeuroBench's test accuracy, a cross-check of `test_accuracy` |

NeuroTrain's loaders are time-major and its readout is a non-spiking integrator, so `src/campaign/neurobench_eval.py` gives NeuroBench a batch-first view of the test loader, predicts from the readout membrane (as `evaluate()` does), and excludes the readout from the activation layers.

---

## Output Structure and Results Generation

### Campaign outputs

Each campaign produces per-experiment outputs plus a campaign-level summary:

```
experiments/<campaign>/
  campaign.yaml                ← copy of the input config
  summary.json                 ← all experiments, one dict per run
  summary.csv                  ← flat table: trainer, model, dataset,
                                  test_accuracy, train_loss, elapsed_s,
                                  epochs, nb_* (NeuroBench columns)
  experiments/
    <exp_name>/
      config.yaml              ← resolved config for this run
      metrics.json             ← per-epoch metrics + NeuroBench results
      log.txt
      optuna/                  ← only when opt: true
        trials.csv
        best_params.yaml
        study.db               ← SQLite, open with optuna-dashboard
```

### Generating tables and heatmaps

```bash
python3 src/results_figure.py experiments/my_bench/
```

This produces a Markdown results table and an accuracy heatmap from each run's `metrics.json` (not from `summary.csv`), via `src/results_figure.py`.

---

## Visualising HPO Results

When `opt: true` is set, NeuroTrain saves an Optuna SQLite study database for each experiment:

```text
experiments/<campaign>/experiments/<exp_name>/optuna/study.db
```

Use [optuna-dashboard](https://github.com/optuna/optuna-dashboard) to inspect trial history, hyperparameter importances, parallel coordinate plots, and convergence behaviour in the browser.

Launch the dashboard using the **absolute path** to the study database:

```bash
optuna-dashboard "sqlite:////absolute/path/to/study.db"
```

For example:

```bash
optuna-dashboard "sqlite:////home/user/neurotrain/experiments/<campaign>/experiments/<exp_name>/optuna/study.db"
```

The dashboard is served at `http://localhost:8080`. Using an absolute path avoids SQLite path-resolution issues, especially inside Singularity or cluster shells.

![optuna-dashboard — trial history, hyperparameter importance, and parallel coordinate plots for a NeuroTrain HPO study](figures/optuna-dashboard-screenshot.png)

---

## Singularity / Apptainer

`src/snn-training-benchmarking.def` builds an Ubuntu 24.04 image with Python 3.12, PyTorch for CUDA 12.8 and the pinned
snnTorch, Tonic and NeuroBench versions. Build it once, from the repository root:

```bash
apptainer build snn-training-benchmarking.sif src/snn-training-benchmarking.def
```

The image holds the environment, not the code: run it from the repository root, with `--nv` to expose the GPU.

```bash
apptainer exec --nv snn-training-benchmarking.sif python3 run_exp_campaign.py --custom config/paper_examples.yaml --name my_exp
apptainer run --nv snn-training-benchmarking.sif --custom config/paper_examples.yaml --name my_exp   # same, via the runscript
make test RUN="apptainer exec --nv snn-training-benchmarking.sif "                                  # the test suite inside the image
```

---

## Dependencies

All are in `requirements.txt`; snnTorch and Tonic are pinned exactly, and every run records their versions.

| Package | Version | Role |
|---|---|---|
| [torch](https://pytorch.org), torchvision | ≥ 2.0, ≥ 0.15 | Core deep learning; static image datasets |
| [snntorch](https://github.com/jeshraghian/snntorch) | 0.9.4 | LIF neuron models, surrogate gradients |
| [tonic](https://github.com/neuromorphs/tonic) | 1.6.0 | Event-based datasets (N-MNIST, DVS Gesture, DVS-CIFAR10, SHD) |
| aedat | ≥ 2.2 | Reading DVS recordings |
| [neurobench](https://github.com/NeuroBench/neurobench) | ≥ 2.3 | Inference metrics of the final measurement pass |
| [optuna](https://optuna.org), optuna-dashboard | ≥ 4.8, ≥ 0.20 | Hyperparameter optimisation and its dashboard |
| numpy, pyyaml, tqdm | ≥ 1.24, ≥ 6.0, ≥ 4.65 | Arrays, config parsing, progress bars |
| matplotlib | ≥ 3.7 | Heatmap generation (`src/results_figure.py`) |
| pytest, pytest-cov, rich | ≥ 7.4, ≥ 4.1, ≥ 13.0 | Test suite and its reports |
| flake8, black | ≥ 6.1, ≥ 23.0 | Linting and formatting |

```bash
pip install -r requirements.txt
```

**Requirements:** Python ≥ 3.11, CUDA optional (MPS and CPU supported via `device: auto`).
