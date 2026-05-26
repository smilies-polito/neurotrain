# NeuroTrain Conference Demo Script

**Topic:** *Local learning rules under hardware weight-precision constraints —
a 10-minute live experiment with NeuroTrain.*

**Narrative:** Neuromorphic hardware motivates local learning rules like OTTT
(no BPTT across time), but hardware also limits weight-storage precision.
Does OTTT pay an extra accuracy cost under 4-bit quantization compared to
standard BPTT?  NeuroTrain makes this a 5-minute experiment.

---

## Section 1 — Pre-demo setup (do at home, not on stage)

### 1.1 Install dependencies

```bash
git clone https://github.com/smilies-polito/neurotrain
cd neurotrain
uv pip install -r requirements.txt
```

This installs all required packages including `neurobench`, `optuna`, and
`optuna-dashboard`.  On HPC clusters, use the Singularity container instead
(see [docs/ADVANCED.md](ADVANCED.md)).

### 1.2 Pre-download datasets

Run these commands on the demo machine so the experiments never hit the network
on stage.  The downloads use the path in `STSF_DATA` (MNIST) and `NMNIST_ROOT`
(N-MNIST); if those variables are unset the loaders default to `../Data/`.

```bash
# Set data roots (adjust paths to match your machine)
export STSF_DATA=/path/to/Data
export NMNIST_ROOT=/path/to/Data/nmnist

# Verify config parses correctly and shows 4 experiments
python3 run_exp_campaign.py \
    --benchmarking config/demo/demo_campaign.yaml \
    --name prefetch_test \
    --dry-run
```

After the dry-run completes, run the smoke test below — that triggers the
actual Tonic/torchvision downloads.

### 1.3 Full smoke test — run before the venue

Temporarily set `epochs: 2` and `n_trials: 1` in both demo configs, run the
commands below, then restore `epochs: 5` and `n_trials: 3`.

```bash
# fp32 baseline smoke test
python3 run_exp_campaign.py \
    --benchmarking config/demo/demo_campaign.yaml \
    --name smoke_fp32 \
    --no-progress

# Quant smoke test
python3 run_exp_campaign.py \
    --benchmarking config/demo/demo_quant.yaml \
    --name smoke_quant \
    --no-progress
```

**What to check in the output:**
- All 4 experiments complete for each run (no "failed" lines in the summary).
- `bptt_quant` and `ottt_quant` accuracies are lower than `bptt` and `ottt`
  on the same dataset (quantization should introduce a visible drop).
- The final summary table prints test accuracies for all 8 experiments.

### 1.4 Pre-computed backup results

Run the full campaign (`epochs: 5`, `n_trials: 3`) ahead of time and keep the
output directories (`experiments/demo_fp32/` and `experiments/demo_quant/`) on
the demo machine.  If the live run fails or is too slow, open the pre-computed
`summary.csv` files directly (see Section 5).

### 1.5 Time the full demo campaign

On the actual demo machine, time both campaigns end-to-end:
```bash
time python3 run_exp_campaign.py \
    --benchmarking config/demo/demo_campaign.yaml \
    --name timing_test \
    --no-progress
```
Note the elapsed time so you know whether the live run will finish within your
demo slot.

---

## Section 2 — Act 1: fp32 baseline

### 2.1 Launch the baseline campaign

```bash
python3 run_exp_campaign.py \
    --benchmarking config/demo/demo_campaign.yaml \
    --name demo_fp32
```

The terminal output looks like:
```
2026-xx-xx [INFO] Campaign output: experiments/demo_fp32
2026-xx-xx [INFO] [1/4] Running: bptt_fc_snn_mnist  (trainer=bptt, ...)
```

### 2.2 Optuna dashboard (while the run is going)

As each experiment starts, the runner logs the SQLite database path.  Look for
a line like:
```
[INFO] Optuna DB written to: experiments/demo_fp32/experiments/bptt_fc_snn_mnist/optuna/study.db
```

Open the dashboard in a second terminal using that path:
```bash
optuna-dashboard sqlite:///experiments/demo_fp32/experiments/bptt_fc_snn_mnist/optuna/study.db
```

Then open `http://127.0.0.1:8080` in a browser.  The dashboard updates live as
trials complete — you can see accuracy vs. learning-rate scatter plots during
the run.

### 2.3 When complete — summary table

```bash
cat experiments/demo_fp32/summary.csv
```

**Key numbers to highlight:**
- BPTT accuracy on MNIST (typically ~97%)
- OTTT accuracy on MNIST (typically ~96–97%)
- Both algorithms on N-MNIST (typically ~97–98%)
- OTTT achieves competitive accuracy using only local, per-timestep credit
  assignment — no global BPTT graph.

---

## Section 3 — Act 2: introducing the quantized trainers

Open the following files in an editor (VS Code split-view works well on stage).

### 3.1 `src/trainers/ottt_quant_trainer.py`

Point to:
- **Class definition** (`class OTTTQuantTrainer(OTTTTrainer):`): *"inherits
  from OTTTTrainer — the full OTTT algorithm is untouched"*
- **`train_sample()`** first line (`result = super().train_sample(data, target)`):
  *"calls super() — every trace hook, timestep loop, and optimizer step runs
  exactly as before"*
- **Quantization block** (the `if self.weight_quant_bits is not None:` section):
  *"three lines: iterate weights, snap each to the nearest value on a 4-bit
  grid, done"*

### 3.2 `src/trainers/__init__.py`

Show the two new lines:
```python
from trainers.ottt_quant_trainer import OTTTQuantTrainer
...
"ottt_quant": OTTTQuantTrainer,
```
*"One import, one registry entry.  The framework discovers it automatically."*

### 3.3 `config/default/trainers/ottt_quant.yaml`

Point to `weight_quant_bits: 4` at the bottom.
*"This is the only new config key.  Everything else is identical to ottt.yaml."*

### 3.4 Repeat for BPTT

Do the same walkthrough for `src/trainers/bptt_quant_trainer.py`,
the `bptt_quant` registry entry, and `config/default/trainers/bptt_quant.yaml`.

### 3.5 Key message

*"Two new files, two registration lines, one new config field each.  Nothing
else in the framework was touched — not the networks, not the datasets, not the
training loop."*

---

## Section 4 — Act 2: running and comparing

### 4.1 Launch the quantized campaign

```bash
python3 run_exp_campaign.py \
    --benchmarking config/demo/demo_quant.yaml \
    --name demo_quant
```

### 4.2 Results table (fill in from your pre-run)

When both campaigns are complete, present the numbers side by side:

```
Algorithm        MNIST    N-MNIST
BPTT  (fp32)     x.xxx    x.xxx
BPTT  (4-bit)    x.xxx    x.xxx    Δ = ...
OTTT  (fp32)     x.xxx    x.xxx
OTTT  (4-bit)    x.xxx    x.xxx    Δ = ...
```

Pull numbers from:
```bash
cat experiments/demo_fp32/summary.csv
cat experiments/demo_quant/summary.csv
```

### 4.3 Scientific question to pose

*"Local rules like OTTT update weights more frequently from noisier local
signals — are they more or less robust to weight quantization than global
backprop?  This table is the beginning of an answer.  NeuroTrain made it a
10-minute experiment."*

### 4.4 Implementation note (for questions from the audience)

This demo uses **weight-storage quantization**: `p.data` is clamped to a
uniform n-bit grid after each optimizer step.  This is a standard proxy for
studying precision sensitivity.  Full quantized arithmetic (quantizing
activations and accumulations) would require hardware simulation and is a
natural next step.

---

## Section 5 — Failure recovery

### 5.1 Live run is too slow

Open the pre-computed summary files directly:
```bash
cat experiments/demo_fp32/summary.csv
cat experiments/demo_quant/summary.csv
```
Say: *"Here are the results from a run I completed earlier — same configs,
same hardware.  Let me walk through what you would see."*

### 5.2 Dataset fails to load

Most likely cause: **Tonic cache path mismatch** — the `NMNIST_ROOT` or
`STSF_DATA` environment variable is not set or points to the wrong directory.

One-line fix:
```bash
export NMNIST_ROOT=/correct/path/to/nmnist
export STSF_DATA=/correct/path/to/mnist
```
Then relaunch the campaign.

### 5.3 Optuna dashboard shows no trials yet

The dashboard polls the SQLite file every few seconds.  Wait 30 seconds after
the first trial starts.  While waiting, explain: *"Each trial samples a
learning rate and runs the full training loop — the dashboard will show the
accuracy for each trial as a scatter plot against the sampled parameter."*

### 5.4 CUDA out of memory

Reduce `batch_size` in the runtime section (default is 256).  Add to the
campaign YAML:
```yaml
runtime:
  batch_size: 128
```
Then relaunch.
