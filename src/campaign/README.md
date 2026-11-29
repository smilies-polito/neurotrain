# Campaign Package

Thin orchestration layer that converts YAML config files into training runs.

## Modules

| File | Purpose |
|------|---------|
| `experiment_spec.py` | `ExperimentSpec` dataclass — the resolved config for one run |
| `config_loader.py`   | YAML loading, deep-merge, per-dataset model resolution |
| `compatibility.py`   | Trainer × model × dataset compatibility matrix |
| `campaign_builder.py`| Builds `list[ExperimentSpec]` from benchmarking or custom YAML |
| `optuna_helpers.py`  | Resolves Optuna attribute blocks to plain values |
| `training_loop.py`   | `train_one_epoch` and `evaluate` functions |
| `results.py`         | Write per-experiment and campaign-level result files |

## Data flow

```
Input YAML
    │
    ▼
campaign_builder  ──→  list[ExperimentSpec]
                               │
               ┌───────────────┼───────────────┐
               │               │               │
           run_exp_campaign.py spawns experiment.py per spec
                               │
                               ▼
                    experiment.py
                      ├─ get_loader(dataset)
                      ├─ get_network(model)
                      ├─ TRAINER_REGISTRY[trainer]
                      ├─ training_loop.train_one_epoch × epochs
                      ├─ training_loop.evaluate
                      └─ metrics_pass.run_metrics_pass (training metrics + neurobench_eval)
                               │
                               ▼
             experiments/<campaign>/<exp_name>/
               config.yaml   metrics.json   log.txt
```

## Config precedence

The user's experiment config always wins over the default YAMLs:

- **Model:** `final = resolve(default model YAML) <- resolve(user model block)`. `resolve` applies
  default -> dataset section -> trainer section (later wins). The user's flat keys count as their
  `default`; their `<dataset>:` / `<trainer>:` sections apply only when that dataset / trainer runs
  (other sections are dropped). So `model.default: {scale_after_lif: 3.0}`, `model: {scale_after_lif: 3.0}`
  and `model.ottt: {...}` all beat the default YAML's `ottt:` section.
- A user value or tunable block (`{value, type, min, max}`) replaces the default value or block as a
  whole; fields are not mixed with the default's `min`/`max`. Write a plain value to freeze a tuned parameter.
- **Trainer, dataset:** default YAML <- user, recursive, user wins.
- Inside the default model YAMLs the trainer section still beats the dataset section.

The same text is in the docstring of `config_loader.py`.

## Adding a new trainer

1. Create `src/trainers/my_trainer.py` implementing `BaseTrainer`.
2. Add it to `TRAINER_REGISTRY` in `src/trainers/__init__.py`.
3. Create `config/default/trainers/my_trainer.yaml` with its defaults.
4. Add compatibility entries in `compatibility.py` if it requires a specific model.
