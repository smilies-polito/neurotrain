# Contributing to NeuroTrain

NeuroTrain grows through contributed trainers, networks and dataloaders. A contribution is reviewed by the maintainers before it is merged, so that every component in the framework states what it supports and can be compared with the others under the same protocol.

## The workflow

1. **Implement** the component and register it: a trainer in `src/trainers/` ([guide](docs/HOW_TO_BENCHMARK_YOUR_TRAINER.md)), a network in `src/networks/`, or a dataloader in `src/datasets/`. The [examples](examples/README.md) show one of each.
2. **Configure** it in YAML: a default file in `config/default/<trainers|models|datasets>/` with its defaults, its declared requirements (`supported_net_types` for trainers and dataloaders, `net_type` for networks, `NEURONS` on a trainer class that supports more than LIF) and, where it has hyperparameters, their search ranges.
3. **Check** it:
   ```bash
   python3 src/campaign/contract_check.py --trainer <name>     # or --model / --dataset
   python3 run_exp_campaign.py --benchmarking <your campaign>.yaml --dry-run
   make test
   ```
4. **Open a pull request** on GitHub with the checklist below filled in. The maintainers review the stated assumptions and the supported configurations before merging.

## What a pull request brings

- **Documentation**: what the component does, in its module docstring; a row in the algorithm table of `README.md` for a trainer.
- **Supported configurations**: the declared requirements above, and a note of combinations it cannot run and why (not applicable, not implemented, or infeasible).
- **A runnable example**: a custom-mode YAML (in `examples/` or `config/`) that runs the component in minutes.
- **A small test**: `tests/test_report_<name>.py`, CPU, seconds, with an entry in `tests/TESTS.md`; for a trainer, a check of its update against the paper's equations or against autograd where one exists.
- **For a published rule**: the source (paper, and code if any) and every deviation from it, with the reason.

The `tess` trainer is a complete example of a contribution: one trainer file, one registry entry, two configuration files (`config/default/trainers/tess.yaml`, `config/benchmarking/tess.yaml`) and a test (`tests/test_report_tess.py`).

## Conventions

- Constructors take explicit arguments (no `**kwargs`); the framework refuses unknown config keys.
- New options are opt-in: they must not change the results of existing configurations.
- One seed per run, `runtime.seed`; a component that needs randomness takes `seed` and derives its generators from it.
