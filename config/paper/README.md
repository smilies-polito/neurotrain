# Paper experiments

The configurations behind every result of the paper (*NeuroTrain: Surveying Local Learning Rules for Spiking Neural Networks with an Open Benchmarking Framework*, revised version). Each experiment has a hyperparameter search (`hpo`) and a final run of the winning configurations (`final`); the final files hold the published winners, so the results can be reproduced without repeating the search.

| Experiment | Paper | Cells | Search | Final run |
|---|---|---|---|---|
| General benchmark (heatmap) | Fig. 5 | 186 | [`../heatmap_a.yaml`](../heatmap_a.yaml), [`../heatmap_b.yaml`](../heatmap_b.yaml), [`../heatmap_tess.yaml`](../heatmap_tess.yaml): 10 trials x 20 epochs | [`heatmap/final_*.yaml`](heatmap/): 20 epochs x 3 seeds |
| Focused benchmark | Tables 5, 6 | 24 | [`detailed_table/hpo.yaml`](detailed_table/hpo.yaml): 40 trials x up to 30 epochs | [`detailed_table/final.yaml`](detailed_table/final.yaml): up to 100 epochs x 5 seeds |
| Alternative neuron models | Table 4 | 15 (+ 6 LIF baselines from the focused benchmark) | [`neuron_types/hpo.yaml`](neuron_types/hpo.yaml): as above | [`neuron_types/final.yaml`](neuron_types/final.yaml): as above |
| E-prop on convolutional networks | Table 7 | 2 (+ the conv cells of the focused benchmark) | [`eprop_conv/hpo.yaml`](eprop_conv/hpo.yaml): as above | [`eprop_conv/final.yaml`](eprop_conv/final.yaml): as above |

Hyperparameters and checkpoints are selected on validation accuracy (a fixed split of the training set, see `src/datasets/validation_split.py`); the test set is evaluated once per final run, at the best-validation epoch. Every final run ends with the measurement pass that gives Table 6's training metrics (epochs to 95%, time per epoch, peak GPU memory, learning state) and NeuroBench inference metrics (spike rate, effective accumulates), under `metrics` in each seed's `metrics.json`.

## Run

From the repository root (datasets download on first use into `src/Data/`, or set `<DATASET>_ROOT`):

```bash
# Final runs from the published winners (one command per experiment; the heatmap is split into 8 jobs)
python3 run_exp_campaign.py --custom config/paper/detailed_table/final.yaml --name table_final
python3 run_exp_campaign.py --custom config/paper/neuron_types/final.yaml   --name neuron_final
python3 run_exp_campaign.py --custom config/paper/eprop_conv/final.yaml     --name eprop_conv_final
python3 run_exp_campaign.py --custom config/paper/heatmap/final_0.yaml      --name heatmap_final_0   # ... final_6, final_tess

# The searches (each cell's best configuration ends up in experiments/<name>/experiments/<cell>/optuna/best_params.yaml)
python3 run_exp_campaign.py --custom config/paper/detailed_table/hpo.yaml --name table_hpo
python3 run_exp_campaign.py --custom config/paper/neuron_types/hpo.yaml   --name neuron_hpo
python3 run_exp_campaign.py --custom config/paper/eprop_conv/hpo.yaml     --name eprop_conv_hpo
python3 run_exp_campaign.py --benchmarking config/heatmap_a.yaml --name heatmap_a   # and heatmap_b, heatmap_tess

# Fig. 5 and the accuracy tables (mean ± std over seeds per cell) from the final runs
python3 src/results_figure.py experiments/heatmap_final_0/   # or a folder holding all eight
```

Add `--dry-run` to any command to list its experiments without running them. A cell is one trainer x network x dataset; to spread a file over several GPUs, run its cells as separate jobs (a custom-mode file with one cell is a valid config). Budget on one GPU (NVIDIA A40 or RTX A5000), as measured in the archived runs: 9 to 10 hours per heatmap final file; 0.1 (BPTT, DVS Gesture RC) to 8 hours (TP, CIFAR-10 Conv) per focused-benchmark final cell, five seeds; the whole general benchmark (search and final runs) took about 850 GPU hours.

## Reproducibility

- **Same configurations.** Every final cell here, resolved by this version of the framework, equals the configuration its archived run recorded (trainer, model and dataset blocks, epochs, seeds, schedule): checked for all 227 final cells on 29 Nov 2026. The two dataset options added since (`augment`, `denoise`) default to what those runs did.
- **Same code.** The runs used framework commits `6946239` (focused benchmark; TP cells with the TP fix of `55f6505`), `1b2b0c2` (neuron types), `75192be` (`eprop_conv`), `0d2b956` and `fce8604` (heatmap and its TESS row). The learning rules and networks those runs used are unchanged since, except where a later fix is described in its commit message (the heatmap's ES-D-RTRL, ETLP, OSTL and OSTTP fixes are in `0d2b956`, before the heatmap ran).
- **Seeds.** Final runs use seeds 0 to N-1 (`runtime.n_seeds`); results repeat up to GPU non-determinism. A new search need not repeat the original winners exactly: the focused-benchmark, neuron-type and `eprop_conv` searches ran with up to 4 parallel Optuna workers per cell sharing one journal, which makes the trial order non-deterministic.
- **Journals.** The searches store their Optuna journal in `logs/paper/<experiment>/<cell>.journal` (relative to the working directory), so an interrupted search resumes where it stopped.
