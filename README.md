# NeuroTrain

**An open benchmarking framework for SNN training algorithms.**


![NeuroTrain framework overview — trainers, networks, and datasets are independently registered components wired at runtime; run_exp_campaign.py enumerates all valid combinations and aggregates results into per-dataset accuracy tables.](docs/figures/snn_framework.png)

NeuroTrain is an open framework for implementing, comparing, and benchmarking SNN training algorithms under shared, controlled conditions. Trainers, networks, and datasets are separate components that follow a shared contract: each declares what it requires, so every compatible combination can be benchmarked from a single config file, and an incompatible one is reported with the requirement it does not meet. Hyperparameter optimization via [Optuna](https://optuna.org) is built-in. This makes it possible to separate algorithmic contributions from experimental choices — something that is typically hard when algorithms live in heterogeneous, one-off codebases.

NeuroTrain accompanies a survey paper providing a comprehensive taxonomy of SNN training algorithms — see the [paper](#citation) for background and the full algorithmic landscape.

Built on **[snnTorch](https://github.com/jeshraghian/snntorch)** (≥ 0.7), **[Tonic](https://github.com/neuromorphs/tonic)** (≥ 1.0), and **[NeuroBench](https://github.com/NeuroBench/neurobench)**.


> <a name="citation"></a>**If you use NeuroTrain in your research, please cite:**
>
> Caviglia, A., Marostica, F., Bardini, R., Savino, A., & Di Carlo, S. (2026). *NeuroTrain: Surveying Local Learning Rules for Spiking Neural Networks with an Open Benchmarking Framework*. arXiv:2605.15058. https://arxiv.org/abs/2605.15058
>
> ```bibtex
> @misc{caviglia2026neurotrainsurveyinglocallearning,
>   title   = {NeuroTrain: Surveying Local Learning Rules for Spiking Neural Networks with an Open Benchmarking Framework},
>   author  = {Alessio Caviglia and Filippo Marostica and Roberta Bardini and Alessandro Savino and Stefano Di Carlo},
>   year    = {2026},
>   eprint  = {2605.15058},
>   archivePrefix = {arXiv},
>   primaryClass  = {cs.NE},
>   url     = {https://arxiv.org/abs/2605.15058},
> }
> ```


<p align="center">
  <img src="docs/figures/LOGO_WEB.png" alt="SMILIES logo" height="40"/>
  <br/>
  Developed at the <strong>SMILIES Research Group</strong>, Dept. of Control and Computer Engineering, Politecnico di Torino.
  <br/>
  <a href="https://www.smilies.polito.it/">Website</a> · <a href="https://www.linkedin.com/company/smilies-polito">LinkedIn</a> · <a href="https://x.com/smiliespolito">𝕏</a>
</p>


## Quickstart

```bash
git clone https://github.com/smilies-polito/neurotrain
cd neurotrain
pip install -r requirements.txt
```

## Run

Every way to launch or test, one line each, from the repository root. Add `--dry-run` to any `run_exp_campaign.py` line to list its experiments, and why each skipped combination is unsupported (N/S), without running anything.

```bash
make test                                                                               # every test, CPU, about 3 min
make test-<name>                                                                        # one test, tests/test_report_<name>.py (index: tests/TESTS.md)
python3 src/campaign/contract_check.py [--trainer N] [--model N] [--dataset N] [--load] # check components against the contract (all if none named)
python3 run_exp_campaign.py --custom config/smoke/metrics_pass.yaml --name metrics_smoke  # GPU smoke: 7 paper cells, 1 epoch; learning state must equal paper Table 6

# Examples of extending NeuroTrain (examples/README.md); the first two need no download and run on CPU in under a minute
python3 run_exp_campaign.py --custom examples/custom_dataloader.yaml --name example_dataloader
python3 run_exp_campaign.py --custom examples/custom_neuron_alif.yaml --name example_alif
python3 run_exp_campaign.py --custom examples/eprop_conv.yaml --name example_eprop_conv

# Your own campaigns
python3 run_exp_campaign.py --benchmarking config/benchmarking/bptt.yaml --name my_bench      # one trainer x every compatible model x dataset, with HPO
python3 run_exp_campaign.py --custom config/paper_examples.yaml --name my_exp                # named experiments with overrides, optional HPO
python3 run_exp_campaign.py --benchmarking config/paper_benchmarking.yaml --name all_trainers # every registered trainer, 10 trials x 20 epochs
python3 src/results_figure.py experiments/<campaign>/                                         # heatmap + accuracy tables from the runs' metrics.json

# Paper experiments: searches and final runs with the published winners (config/paper/README.md)
python3 run_exp_campaign.py --benchmarking config/heatmap_a.yaml --name heatmap_a             # Fig. 5 search, part a (b: heatmap_b.yaml; TESS row: heatmap_tess.yaml; a + b = heatmap.yaml)
python3 run_exp_campaign.py --custom config/paper/heatmap/final_0.yaml --name heatmap_final_0 # Fig. 5 final runs, 8 files: final_0 ... final_6, final_tess
python3 run_exp_campaign.py --custom config/paper/detailed_table/hpo.yaml --name table_hpo    # Tables 5-6 search
python3 run_exp_campaign.py --custom config/paper/detailed_table/final.yaml --name table_final # Tables 5-6 final runs (with the measurement pass)
python3 run_exp_campaign.py --custom config/paper/neuron_types/hpo.yaml --name neuron_hpo     # Table 4 search
python3 run_exp_campaign.py --custom config/paper/neuron_types/final.yaml --name neuron_final # Table 4 final runs
python3 run_exp_campaign.py --custom config/paper/eprop_conv/hpo.yaml --name eprop_conv_hpo   # Table 7 search
python3 run_exp_campaign.py --custom config/paper/eprop_conv/final.yaml --name eprop_conv_final # Table 7 final runs

# Single trainers: correctness checks (CPU, seconds) and a smoke run
make test-tess                                                                          # TESS: fixed-batch learning checks on FC, Conv and VGG9
make test-eprop-conv                                                                    # eprop_conv: exact form vs the per-synapse equations and vs autograd
make test-eprop-ff                                                                      # eprop_ff: gradient check against autograd
python3 run_exp_campaign.py --custom config/smoke/tess.yaml --name tess_smoke           # TESS: 1 epoch of Fashion-MNIST on FC and Conv, plus a 2-trial HPO (GPU)
```

---

## Installation

**Requirements:** Python ≥ 3.9, PyTorch ≥ 2.0. CUDA is optional — CPU and MPS are supported via `device: auto`.

```bash
pip install -r requirements.txt
```

For reproducible execution on HPC clusters, a Singularity/Apptainer container definition is provided. See [docs/ADVANCED.md — Singularity](docs/ADVANCED.md#singularity--apptainer) for build and run instructions.

---

## Contents

- [Benchmark Your Algorithm](#benchmark-your-snn-training-algorithm)
- [Examples of extending NeuroTrain](examples/README.md) · [Contributing](CONTRIBUTING.md) · [Paper experiments](config/paper/README.md)
- [Run Custom Experiments](#run-custom-experiments)
- [How NeuroTrain Works](#design-principles)
- [Repository Structure](#repository-structure)
- [Implemented Algorithms](#implemented-algorithms)
- [Datasets and Preprocessing](#datasets-and-preprocessing)
- [Roadmap](#roadmap)
- [Current Results](#current-results)

<details>
<summary>Advanced / Development</summary>

- [Configuration System](docs/ADVANCED.md#configuration-system)
- [Final Measurement Pass (training and NeuroBench metrics)](docs/ADVANCED.md#final-measurement-pass)
- [Output Structure and Results Generation](docs/ADVANCED.md#output-structure-and-results-generation)
- [Visualising HPO Results](docs/ADVANCED.md#visualising-hpo-results)
- [Singularity / Apptainer](docs/ADVANCED.md#singularity--apptainer)
- [Dependencies](docs/ADVANCED.md#dependencies)

</details>

---

# Benchmark Your SNN Training Algorithm

> NeuroTrain is designed for researchers who have developed a new SNN training algorithm and want to benchmark it systematically under fair, controlled conditions. For a complete step-by-step guide see **[`docs/HOW_TO_BENCHMARK_YOUR_TRAINER.md`](docs/HOW_TO_BENCHMARK_YOUR_TRAINER.md)**.

The typical workflow proceeds in four steps:

**Step 1 — Implement your trainer.**
Create `src/trainers/<name>_trainer.py` extending `BaseTrainer`, implement `train_sample()` and `reset()`, then register it in `src/trainers/__init__.py`:

```python
from trainers.my_trainer import MyTrainer
TRAINER_REGISTRY["my_trainer"] = MyTrainer
```

**Step 2 — Add default config and compatibility.**
Create `config/default/trainers/my_trainer.yaml` with default hyperparameters and the `supported_net_types` list. Compatibility with models and datasets is resolved automatically from these YAML fields — no separate registration needed.

**Step 3 — Run HPO.**
Create a custom YAML (e.g. `config/custom/my_trainer.yaml`) with `opt: true` and tunable parameter blocks. Run:

```bash
python3 run_exp_campaign.py --custom config/custom/my_trainer.yaml --name my_trainer_hpo
```

Optuna runs a study for each experiment and writes the best config to `experiments/<name>/<exp>/optuna/best_params.yaml`.

**Step 4 — Run your benchmark and generate results.**

```bash
# Option A — your trainer only, against all compatible combinations
python3 run_exp_campaign.py --benchmarking config/benchmarking/my_trainer.yaml --name my_bench

# Option B — rerun the full matrix including your trainer
python3 run_exp_campaign.py --benchmarking config/paper_benchmarking.yaml --name full_bench

# Tables + heatmap, built from each run's metrics.json (not summary.csv)
python3 src/results_figure.py experiments/my_bench/
```

---

# Run Custom Experiments

NeuroTrain supports a wide range of customisation — from selecting a specific subset of algorithms for a campaign, to overriding individual hyperparameters, to adding entirely new trainers, models, and datasets. Any combination the components declare compatible can be run.

For a complete guide see **[`docs/HOW_TO_RUN_CUSTOM_EXPERIMENTS.md`](docs/HOW_TO_RUN_CUSTOM_EXPERIMENTS.md)**. A quick overview:

- **Custom benchmarking campaign** — create your own benchmarking YAML selecting any subset of trainers, models, and datasets:

```bash
python3 run_exp_campaign.py --benchmarking config/custom/my_campaign.yaml --name my_bench
```

- **Custom parameters** — override any default hyperparameter (trainer, model, or dataset) in a custom YAML without touching the default configs (see `config/paper_examples.yaml` for example syntax):

```bash
python3 run_exp_campaign.py --custom config/custom/my_exp.yaml --name my_exp
```

- **New components** — add your own trainer ([guide](docs/HOW_TO_BENCHMARK_YOUR_TRAINER.md)), model, or dataset and use them in any campaign immediately after registration.

- **HPO on any of the above** — add `opt: true` and tunable blocks to any experiment in either mode.

---

## Design Principles

NeuroTrain separates three concerns — *how to train*, *what to train*, and *what data to use* — and wires them together at runtime from a YAML config.

```
Input YAML (benchmarking or custom)
    │
    ▼
campaign_builder  ──→  list[ExperimentSpec]
                               │
           run_exp_campaign.py spawns experiment.py per spec
                               │
                               ▼
                    experiment.py
                      ├─ get_loader(dataset)
                      ├─ get_network(model)
                      ├─ TRAINER_REGISTRY[trainer]
                      ├─ train_one_epoch × epochs
                      ├─ evaluate
                      └─ metrics_pass  (final runs: training metrics + NeuroBench inference metrics)
                               │
                               ▼
             experiments/<campaign>/
               summary.json   summary.csv
               <exp_name>/  config.yaml  metrics.json  log.txt
```

Every trainer implements `train_sample()` and `reset()` from `BaseTrainer`. Every network implements `forward()` and `reset()` from `BaseSNN`. Compatibility between trainers, models, and datasets is declared via `supported_net_types` in each component's default YAML and resolved automatically by `src/campaign/compatibility.py`, which also says why a combination is unsupported; the neuron models a trainer supports are declared in its `NEURONS`. `src/campaign/contract_check.py` checks a new component against this contract.

## Repository Structure

```
neurotrain/
│
├── run_exp_campaign.py            # Main entry point (benchmarking + custom modes)
├── experiment.py                  # Single-experiment runner (called per spec)
│
├── config/
│   ├── paper/                     # The paper's experiments: searches + final runs with the published winners
│   ├── heatmap*.yaml              # Fig. 5 searches (general benchmark)
│   ├── paper_benchmarking.yaml    # Full benchmark matrix (every registered trainer, HPO)
│   ├── paper_examples.yaml        # Custom mode: named example experiments with overrides + HPO
│   ├── default/
│   │   ├── trainers/              # One YAML per trainer (defaults + tunable blocks)
│   │   ├── models/                # One YAML per network (with per-dataset sections)
│   │   └── datasets/              # One YAML per dataset (timesteps, batch size, etc.)
│   ├── benchmarking/              # Per-trainer benchmarking configs
│   ├── custom/                    # User-created experiment files — create this directory locally (not tracked by git)
│   ├── vgg9/                      # VGG9-specific experiment configs
│   └── archive/                   # Configs the sweep skips (see its README)
│
├── src/
│   ├── trainers/                  # Learning algorithm implementations
│   │   ├── base_trainer.py        # Abstract interface: train_sample() + reset()
│   │   ├── __init__.py            # TRAINER_REGISTRY — maps name → class
│   │   └── …                      # One file per algorithm
│   ├── networks/                  # SNN architectures (fc_snn, r_snn, conv_snn, vgg9*)
│   ├── datasets/                  # Dataset loaders
│   ├── campaign/                  # Orchestration layer
│   │   ├── campaign_builder.py    # Builds ExperimentSpec list from YAML
│   │   ├── compatibility.py       # Trainer × model × dataset compatibility
│   │   ├── config_loader.py       # YAML loading and deep-merge logic
│   │   ├── training_loop.py       # train_one_epoch, evaluate
│   │   ├── metrics_pass.py        # Final measurement pass: training metrics (learning state, memory, time)
│   │   ├── neurobench_eval.py     # NeuroBench inference metrics
│   │   ├── contract_check.py      # Contract self-check of a trainer, network or dataloader
│   │   ├── optuna_helpers.py      # Tunable block resolution
│   │   └── results.py             # Output writing (summary.csv, summary.json)
│   └── results_figure.py          # Heatmap + tables from run folders' metrics.json
│
├── examples/                      # Runnable examples: custom dataloader, custom neuron (ALIF), eprop_conv
├── tests/                         # One report per feature (index: tests/TESTS.md)
├── CONTRIBUTING.md                # Pull-request workflow for new components
├── docs/
│   ├── HOW_TO_BENCHMARK_YOUR_TRAINER.md
│   ├── HOW_TO_RUN_CUSTOM_EXPERIMENTS.md
│   ├── ADVANCED.md                # Config system, measurement pass, output, HPO, Singularity
│   └── figures/                   # snn_framework.png, optuna-dashboard-screenshot.png, LOGO_WEB.png
└── pyproject.toml
```

---

## Implemented Algorithms

| Algorithm | Key | Networks |
|---|---|---|
| Backpropagation Through Time | `bptt` | FC · RC · Conv · VGG9 |
| Deep Continuous Local Learning | `decolle` | FC · Conv |
| Eligibility Propagation | `eprop` | RC |
| E-prop on feed-forward networks (extension) | `eprop_ff` | FC |
| E-prop on convolutional networks (extension) | `eprop_conv` | Conv |
| Event-Driven Symmetric RTRL | `esd_rtrl` | FC · RC · Conv |
| Event-based Three-factor Local Plasticity | `etlp` | FC · RC |
| Online Spatio-Temporal Learning | `ostl` | FC · RC |
| OSTL with Target Projection | `osttp` | FC · RC |
| Online Training Through Time | `ottt` | FC · RC · Conv · VGG9 |
| Spiking Time Sparse Feedback | `stsf` | FC |
| Temporally and Spatially Local learning rule (TESS) | `tess` | FC · Conv · VGG9 |
| Trace Propagation | `tp` | FC · RC · Conv · VGG9 |

Each algorithm is registered in `src/trainers/__init__.py` via `TRAINER_REGISTRY`. Network compatibility is declared in `config/default/trainers/<name>.yaml` via the `supported_net_types` field and resolved automatically — no manual wiring needed.

**Neuron models.** The benchmark networks use LIF neurons; `r_snn_swap` and `conv_snn_swap` take the hidden neuron as a setting: snnTorch's Synaptic and Alpha, and a custom adaptive LIF (ALIF/RALIF, Bellec et al. 2020; `src/networks/neurons.py`). Each trainer declares the neurons its update equations handle (`NEURONS`): BPTT and OTTT all of them, DECOLLE the convolutional ones, E-prop RALIF (with the adaptation-aware eligibility traces) and RSynaptic; every other trainer LIF only, and any other pairing is refused before training with an error naming trainer and neuron.

---

## Datasets and Preprocessing

Each dataloader exposes the preprocessing options suited to its input; they are set in the dataset block of a config (defaults in `config/default/datasets/`), and every run records them in its `config.yaml`. Augmentation applies to the training split only.

| Dataset | Options |
|---|---|
| MNIST, Fashion-MNIST | `T`; `direct_coding`: rate coding (Poisson spikes, default) or direct coding (the analog image at every step); `augment`: random crop |
| CIFAR-10, SVHN | `T`; `direct_coding` (default: direct); `augment`: random crop, plus horizontal flip for CIFAR-10 |
| N-MNIST | `T`; `binning`: a fixed number of bins per recording (`n_time_bins`) or bins of fixed duration (`time_window`); `denoise`: removes events with no neighbouring event within the window (microseconds, 0 = off); `augment`: random spatial shift. Frames hold raw event counts |
| DVS Gesture | `T`; `binning`; `resolution` of the frames (events of merged pixels are summed); `denoise`; `augment`: random spatial shift (no flip: left- and right-hand gestures are different classes) |
| DVS-CIFAR10 | `T`; `binning`; `resolution`; `denoise`; `augment`: random spatial shift and horizontal flip |
| SHD | `bin_width` and `duration` kept from the start of each recording; `T` = duration / bin width |

`augment` is off by default, except for CIFAR-10 and SVHN, whose default YAMLs keep the random crop (and flip) that direct coding always applied in the reported runs; `denoise` defaults to 10 ms as in those runs.

---

## Roadmap

Planned additions/improvements to the NeuroTrain framework.

### Algorithms
- [ ] ELL/BELL/FELL
- [ ] S-TLLR
- [x] TESS
- [ ] STOP
- [ ] OTPE

### Networks & Datasets
- [ ] Add support to **ResNet** type architectures

### Framework Features
- [x] Improve **trainer** x **network** contract to ease addition of new elements (declared requirements, compatibility reasons, contract self-check)
- [ ] **Standardize** generic parts of trainers to improve **modularity** and ease future development
- [ ] Perform a through campaign on **VGG9** networks and include results.

---

<details>
<summary><h1>Current Results</h1></summary>

The results of the revised paper. Every number below can be reproduced from [`config/paper/`](config/paper/README.md).

## General benchmark (paper Fig. 5)

Every compatible trainer x network x dataset. Each configuration was tuned with 10 Optuna trials of up to 20 epochs (selection on validation accuracy) and then trained for 20 epochs with three seeds; cells show test accuracy at the best-validation epoch, mean ± std over the seeds. **Conv** is 64C3-128C3-MP2-256C3-MP2-256C3-MP2-FC on every dataset; the FC and RC widths per dataset are in [`config/default/models/`](config/default/models/), and all trainers that support RC, E-prop included, use the same RC network. "—" marks an unsupported combination (N/S): the trainer does not support the network, or the network does not accept the dataset's input (Conv on SHD). The hatched cell is within 5 points of chance.

![General benchmark heatmap](docs/figures/general_benchmark_heatmap.png)

#### CIFAR-10

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 81.0% ± 0.2 (n=3) | 47.6% ± 0.3 (n=3) | 47.7% ± 0.7 (n=3) |
| DECOLLE | 64.1% ± 1.2 (n=3) | 44.8% ± 0.1 (n=3) | — |
| E-prop | — | — | 51.4% ± 0.4 (n=3) |
| ESD-RTRL | 80.3% ± 0.4 (n=3) | 50.7% ± 0.3 (n=3) | 50.8% ± 0.4 (n=3) |
| ETLP | — | 36.1% ± 0.4 (n=3) | 38.9% ± 0.2 (n=3) |
| OSTL | — | 48.8% ± 0.2 (n=3) | 50.3% ± 0.4 (n=3) |
| OSTTP | — | 35.5% ± 0.2 (n=3) | 39.1% ± 0.3 (n=3) |
| OTTT | 66.0% ± 1.6 (n=3) | 46.6% ± 0.3 (n=3) | 47.9% ± 0.2 (n=3) |
| STSF | — | 29.1% ± 0.9 (n=3) | — |
| TESS | 50.3% ± 0.7 (n=3) | 37.9% ± 0.1 (n=3) | — |
| TP | 56.7% ± 2.2 (n=3) | 31.2% ± 0.4 (n=3) | 35.3% ± 0.5 (n=3) |

#### DVS-CIFAR10

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 57.5% ± 1.9 (n=3) | 32.1% ± 0.1 (n=3) | 29.0% ± 0.8 (n=3) |
| DECOLLE | 46.7% ± 1.4 (n=3) | 30.9% ± 1.5 (n=3) | — |
| E-prop | — | — | 32.3% ± 1.0 (n=3) |
| ESD-RTRL | 55.5% ± 1.5 (n=3) | 31.6% ± 0.2 (n=3) | 33.4% ± 0.7 (n=3) |
| ETLP | — | 25.9% ± 1.7 (n=3) | 28.4% ± 1.2 (n=3) |
| OSTL | — | 31.6% ± 0.6 (n=3) | 19.3% ± 1.1 (n=3) |
| OSTTP | — | 24.9% ± 2.1 (n=3) | 28.7% ± 0.9 (n=3) |
| OTTT | 49.3% ± 0.9 (n=3) | 31.5% ± 1.7 (n=3) | 32.1% ± 1.3 (n=3) |
| STSF | — | 20.3% ± 1.7 (n=3) | — |
| TESS | 46.6% ± 1.9 (n=3) | 26.9% ± 0.7 (n=3) | — |
| TP | 52.8% ± 1.4 (n=3) | 20.7% ± 1.6 (n=3) | 22.4% ± 0.7 (n=3) |

#### DVSGesture

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 76.3% ± 6.4 (n=3) | 69.8% ± 3.3 (n=3) | 70.8% ± 1.7 (n=3) |
| DECOLLE | 66.9% ± 3.8 (n=3) | 69.2% ± 0.8 (n=3) | — |
| E-prop | — | — | 72.6% ± 0.4 (n=3) |
| ESD-RTRL | 82.7% ± 1.2 (n=3) | 73.0% ± 1.0 (n=3) | 73.7% ± 1.7 (n=3) |
| ETLP | — | 25.4% ± 2.4 (n=3) | 24.7% ± 4.2 (n=3) |
| OSTL | — | 40.8% ± 1.1 (n=3) | 47.6% ± 3.5 (n=3) |
| OSTTP | — | 28.0% ± 1.0 (n=3) | 29.3% ± 0.6 (n=3) |
| OTTT | 72.6% ± 3.2 (n=3) | 69.3% ± 2.0 (n=3) | 71.2% ± 2.3 (n=3) |
| STSF | — | 36.9% ± 6.5 (n=3) | — |
| TESS | 72.3% ± 3.7 (n=3) | 68.7% ± 1.5 (n=3) | — |
| TP | 79.5% ± 3.0 (n=3) | 69.6% ± 1.9 (n=3) | 62.4% ± 10.4 (n=3) |

#### Fashion-MNIST

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 90.2% ± 0.4 (n=3) | 88.9% ± 0.1 (n=3) | 88.4% ± 0.1 (n=3) |
| DECOLLE | 89.8% ± 0.2 (n=3) | 88.3% ± 0.1 (n=3) | — |
| E-prop | — | — | 88.7% ± 0.1 (n=3) |
| ESD-RTRL | 90.7% ± 0.1 (n=3) | 89.2% ± 0.1 (n=3) | 88.3% ± 0.1 (n=3) |
| ETLP | — | 85.2% ± 0.2 (n=3) | 84.0% ± 0.0 (n=3) |
| OSTL | — | 87.1% ± 0.1 (n=3) | 87.3% ± 0.1 (n=3) |
| OSTTP | — | 85.1% ± 0.1 (n=3) | 83.9% ± 0.2 (n=3) |
| OTTT | 88.9% ± 0.4 (n=3) | 88.3% ± 0.2 (n=3) | 86.9% ± 0.4 (n=3) |
| STSF | — | 84.2% ± 0.3 (n=3) | — |
| TESS | 86.8% ± 0.2 (n=3) | 84.8% ± 0.1 (n=3) | — |
| TP | 87.4% ± 0.3 (n=3) | 86.2% ± 0.2 (n=3) | 86.0% ± 0.1 (n=3) |

#### MNIST

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 99.4% ± 0.0 (n=3) | 98.1% ± 0.1 (n=3) | 98.1% ± 0.1 (n=3) |
| DECOLLE | 99.4% ± 0.1 (n=3) | 97.5% ± 0.0 (n=3) | — |
| E-prop | — | — | 98.2% ± 0.1 (n=3) |
| ESD-RTRL | 99.4% ± 0.0 (n=3) | 98.1% ± 0.1 (n=3) | 98.2% ± 0.1 (n=3) |
| ETLP | — | 93.1% ± 0.2 (n=3) | 92.9% ± 0.4 (n=3) |
| OSTL | — | 96.2% ± 0.1 (n=3) | 97.5% ± 0.1 (n=3) |
| OSTTP | — | 93.4% ± 0.1 (n=3) | 93.3% ± 0.1 (n=3) |
| OTTT | 99.3% ± 0.1 (n=3) | 97.6% ± 0.1 (n=3) | 98.0% ± 0.1 (n=3) |
| STSF | — | 93.1% ± 0.4 (n=3) | — |
| TESS | 98.8% ± 0.1 (n=3) | 92.2% ± 0.1 (n=3) | — |
| TP | 99.0% ± 0.1 (n=3) | 97.2% ± 0.1 (n=3) | 97.2% ± 0.0 (n=3) |

#### N-MNIST

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 99.2% ± 0.0 (n=3) | 97.8% ± 0.1 (n=3) | 97.6% ± 0.1 (n=3) |
| DECOLLE | 99.2% ± 0.1 (n=3) | 97.3% ± 0.1 (n=3) | — |
| E-prop | — | — | 97.7% ± 0.0 (n=3) |
| ESD-RTRL | 99.1% ± 0.1 (n=3) | 97.5% ± 0.1 (n=3) | 97.2% ± 0.1 (n=3) |
| ETLP | — | 93.0% ± 0.1 (n=3) | 92.7% ± 0.3 (n=3) |
| OSTL | — | 96.5% ± 0.1 (n=3) | 96.1% ± 0.2 (n=3) |
| OSTTP | — | 92.8% ± 0.1 (n=3) | 92.7% ± 0.3 (n=3) |
| OTTT | 98.9% ± 0.1 (n=3) | 97.6% ± 0.1 (n=3) | 97.1% ± 0.1 (n=3) |
| STSF | — | 80.1% ± 2.3 (n=3) | — |
| TESS | 98.2% ± 0.0 (n=3) | 90.6% ± 0.0 (n=3) | — |
| TP | 98.6% ± 0.1 (n=3) | 93.6% ± 0.4 (n=3) | 92.3% ± 0.4 (n=3) |

#### SHD

| Algorithm | FC-SNN | R-SNN |
|---|---|---|
| BPTT | 72.2% ± 0.4 (n=3) | 75.7% ± 1.5 (n=3) |
| DECOLLE | 67.8% ± 1.3 (n=3) | — |
| E-prop | — | 71.9% ± 1.2 (n=3) |
| ESD-RTRL | 62.2% ± 0.8 (n=3) | 78.6% ± 2.5 (n=3) |
| ETLP | 15.9% ± 3.9 (n=3) | 9.4% ± 0.5 (n=3) (chance) |
| OSTL | 26.0% ± 2.8 (n=3) | 25.3% ± 1.5 (n=3) |
| OSTTP | 14.2% ± 1.5 (n=3) | 12.7% ± 1.3 (n=3) |
| OTTT | 65.8% ± 0.8 (n=3) | 76.8% ± 1.7 (n=3) |
| STSF | 25.4% ± 5.1 (n=3) | — |
| TESS | 63.2% ± 1.8 (n=3) | — |
| TP | 51.2% ± 2.7 (n=3) | 48.0% ± 0.5 (n=3) |

#### SVHN

| Algorithm | Conv-SNN | FC-SNN | R-SNN |
|---|---|---|---|
| BPTT | 93.9% ± 0.2 (n=3) | 79.1% ± 0.1 (n=3) | 79.3% ± 0.4 (n=3) |
| DECOLLE | 84.8% ± 1.7 (n=3) | 79.7% ± 0.2 (n=3) | — |
| E-prop | — | — | 81.3% ± 0.1 (n=3) |
| ESD-RTRL | 93.7% ± 0.2 (n=3) | 81.5% ± 0.4 (n=3) | 81.4% ± 0.1 (n=3) |
| ETLP | — | 46.7% ± 2.8 (n=3) | 56.1% ± 0.5 (n=3) |
| OSTL | — | 78.9% ± 0.4 (n=3) | 80.1% ± 0.3 (n=3) |
| OSTTP | — | 34.4% ± 0.9 (n=3) | 56.0% ± 0.8 (n=3) |
| OTTT | 89.7% ± 0.4 (n=3) | 77.1% ± 0.3 (n=3) | 79.5% ± 0.3 (n=3) |
| STSF | — | 25.0% ± 2.5 (n=3) | — |
| TESS | 60.5% ± 4.6 (n=3) | 61.8% ± 0.4 (n=3) | — |
| TP | 87.2% ± 1.3 (n=3) | 62.4% ± 0.8 (n=3) | 68.6% ± 0.4 (n=3) |

*mean ± std over seeds, n = seeds in the cell; hatched red cell = mean accuracy within 5 points of chance (1/classes)*

## Focused benchmark (paper Table 5)

Five trainers that assign credit in different ways, six dataset-architecture settings, a larger budget: 40 trials of up to 30 epochs, then five seeds of up to 100 epochs; test accuracy (%) at the best-validation epoch, mean ± std. Training cost and inference activity of these runs (paper Table 6) are in each run's `metrics.json`.

| Trainer | F-MNIST FC | F-MNIST RC | CIFAR-10 Conv | DVS Gesture Conv | DVS Gesture RC | SHD RC |
|---|---|---|---|---|---|---|
| BPTT | 89.43 ± 0.12 | 89.06 ± 0.17 | 86.58 ± 0.19 | 84.77 ± 1.50 | 69.55 ± 2.92 | 80.14 ± 0.95 |
| OTTT | 88.81 ± 0.32 | 88.42 ± 0.24 | 83.53 ± 0.63 | 81.14 ± 1.55 | 67.58 ± 0.99 | 79.97 ± 1.82 |
| DECOLLE | 89.43 ± 0.22 | N/S | 74.07 ± 0.78 | 84.02 ± 0.73 | N/S | N/S |
| E-prop | N/S | 89.13 ± 0.19 | N/S | N/S | 72.95 ± 3.60 | 77.84 ± 0.69 |
| E-prop Conv (extension, Table 7) | N/S | N/S | 72.77 ± 0.75 | 80.45 ± 2.58 | N/S | N/S |
| TP | 89.03 ± 0.20 | 88.87 ± 0.14 | 71.81 ± 0.41 | 82.80 ± 2.27 | 70.61 ± 2.43 | 73.84 ± 1.72 |

---

## VGG9 Networks (earlier campaign, not in the paper)

The framework also supports VGG9 architectures. They are tested separately from the standard experiments given the increased training time and complexity. Results below cover the trainers that support VGG9 (BPTT, OTTT, TP) on the more complex datasets (CIFAR10, SVHN, DVSCifar10, DVSGesture), using two VGG9 variants. VGG9 Optuna HPO configs are stored in [`config/vgg9/`](config/vgg9/) following the naming convention `{trainer}_vgg9{v1|v2}_{dataset}.yaml`.

### VGG9 Architecture Variants

Trainers that support VGG9 are benchmarked with two variants. The results are on 100 epochs of training with a minimal exploration. Results will be updated as we explore more hyperparameters and run more epochs.
Both variants share the same base convolutional structure with 8 layers (64, 128, 256, 256, 512, 512, 512, 512 channels).

**VGG9v1**
- **Head**: Global linear classifier (no temporal integration)
- **Pooling**: Average pooling 2×2 after blocks 2 and 4
- **Fixed params**: Sigmoid surrogate function, Conv gain = 1.0, scaling after LIF

**VGG9v2**
- **Head**: Leaky integrator with temporal pooling integration (2×2 spatial, leak 1.0)
- **Pooling**: MaxPool 2×2 after blocks 2, 4, 6; AdaptiveAvgPool 2×2 after block 8
- **Fixed params**: Arctangent surrogate function, Conv gain = 1.8, no scaling after LIF

### VGG9 Results

| Trainer | Network | CIFAR10 | SVHN | DVSCifar10 | DVSGesture |
| ------- | ------- | :-----: | :--: | :--------: | :--------: |
| BPTT | VGG9v1 | 0.100 🟡  | 0.067 🟡  | 0.085 🟡  | 0.091 🟡  |
| BPTT | VGG9v2 | 0.910 🟢 | 0.960 🟢 | 0.626 🟡  | 0.894 🟢 |
| OTTT | VGG9v1 | 0.525 🟡  | 0.485 🟡 | 0.100 🟡 | 0.091 🟡 |
| OTTT | VGG9v2 | 0.666 🟡  | 0.224 🟡  | 0.587 🟡 | 0.091 🟡 |
| TP | VGG9v1 | 0.534 🟡  | 0.311 🟡 | 0.375 🟡 | 0.920 🟢 |
| TP | VGG9v2 | 0.750 🟡  | 0.944 🟢 | 0.311 🟡 | 0.882 🟢 |

### VGG9 HPO Config Files

All HPO configs use Optuna (50 trials, TPE sampler). Run any single config with:

```bash
python run_exp_campaign.py --custom config/vgg9/<config>.yaml --name vgg9_run
```

| Trainer | Network | CIFAR10 | SVHN | DVSCifar10 | DVSGesture |
| ------- | ------- | ------- | ---- | ---------- | ---------- |
| BPTT | VGG9v1 | `bptt_vgg9v1_cifar10.yaml` | `bptt_vgg9v1_svhn.yaml` | `bptt_vgg9v1_dvscifar10.yaml` | `bptt_vgg9v1_dvsgesture.yaml` |
| BPTT | VGG9v2 | `bptt_vgg9v2_cifar10.yaml` | `bptt_vgg9v2_svhn.yaml` | `bptt_vgg9v2_dvscifar10.yaml` | `bptt_vgg9v2_dvsgesture.yaml` |
| OTTT | VGG9v1 | `ottt_vgg9v1_cifar10.yaml` | `ottt_vgg9v1_svhn.yaml` | `ottt_vgg9v1_dvscifar10.yaml` | `ottt_vgg9v1_dvsgesture.yaml` |
| OTTT | VGG9v2 | `ottt_vgg9v2_cifar10.yaml` | `ottt_vgg9v2_svhn.yaml` | `ottt_vgg9v2_dvscifar10.yaml` | `ottt_vgg9v2_dvsgesture.yaml` |
| TP | VGG9v1 (archived, see `config/archive/`) | `tp_vgg9v1_cifar10.yaml` | `tp_vgg9v1_svhn.yaml` | `tp_vgg9v1_dvscifar10.yaml` | `tp_vgg9v1_dvsgesture.yaml` |
| TP | VGG9v2 | `tp_vgg9v2_cifar10.yaml` | `tp_vgg9v2_svhn.yaml` | `tp_vgg9v2_dvscifar10.yaml` | `tp_vgg9v2_dvsgesture.yaml` |

</details>
