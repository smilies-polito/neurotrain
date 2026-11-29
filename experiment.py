#!/usr/bin/env python3
"""
Single-experiment runner.

Receives a fully resolved ExperimentSpec (as a JSON file path), trains the
specified (trainer × model × dataset) combination, runs the final measurement pass
(training metrics and NeuroBench inference metrics), and writes results to the output directory.

Usage:
    python3 experiment.py <spec_json_path> <output_dir>

Called by run_exp_campaign.py for each experiment in the campaign.
You can also call it directly for debugging a single experiment.

When spec.opt is True, an Optuna study is run instead of a single training run.
Each trial samples new hyper-parameters from the search space defined in the
YAML config (tunable blocks: {value, type, min, max, list}).  Study artefacts
(trials.csv, best_params.yaml) are written to <output_dir>/optuna/.
"""

import contextlib
import gc
import json
import logging
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from snntorch import SpikingNeuron

# ── Path setup ─────────────────────────────────────────────────────────────
_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from campaign.experiment_spec import ExperimentSpec
from campaign.results import (
    experiment_dir,
    git_hash,
    save_experiment_config,
    save_experiment_metrics,
)
from campaign.training_loop import evaluate, measure_initial_firing_rate, train_one_epoch
from datasets import LOADER_REGISTRY
from networks import NETWORK_REGISTRY
from trainers import TRAINER_REGISTRY
from trainers.base_trainer import neuron_problem, trainer_state_path
from campaign.metrics_pass import run_metrics_pass


# Keys in YAML configs used only by the compatibility system (campaign/compatibility.py).
# They must be stripped before passing config dicts to constructors.
_CONFIG_METADATA_KEYS = {"supported_net_types", "net_type"}

def batch_size_of(spec: ExperimentSpec) -> int:
    """Batch size of the loaders and the trainer: the dataset YAML's `batch_size` (D19),
    or `runtime.batch_size` when a config sets it explicitly (it wins)."""
    size = spec.runtime.get("batch_size", spec.dataset.get("batch_size"))
    if size is None:
        raise ValueError(f"{spec.name}: no batch_size in the dataset block or in runtime")
    return int(size)


def _strip_metadata(cfg: dict) -> dict:
    """Remove campaign-level metadata keys that are not constructor arguments."""
    return {k: v for k, v in cfg.items() if k not in _CONFIG_METADATA_KEYS}


def _cleanup_trial() -> None:
    """Drop everything a finished (or crashed) trial left behind.

    snntorch appends every neuron to the class-level list ``SpikingNeuron.instances`` and
    never clears it, so without this every neuron of every trial stays alive with its state
    tensors. Order matters: clear the list first, then gc.collect() (resolves Python
    reference cycles, e.g. trainer <-> network, so their tensors are finalised), then
    empty_cache() (returns the freed CUDA memory to the allocator).
    """
    SpikingNeuron.instances.clear()
    gc.collect()
    torch.cuda.empty_cache()


def _save_best(network, trainer, weights_path: Path) -> None:
    """Best-epoch weights, plus the trainer's own state in a file beside them if it has any (D22)."""
    torch.save(network.state_dict(), weights_path)
    state = trainer.checkpoint_state()
    if state is not None:
        torch.save(state, trainer_state_path(weights_path))


def _train_and_evaluate(spec: ExperimentSpec, out: Path, log: logging.Logger, trial=None) -> dict:
    """Single entry point for every trial and inline experiment.

    Runs the cleanup step at the start and in a ``finally``, so the neuron list is empty
    when this returns, whether the run finished, was pruned (TrialPruned) or raised.
    """
    _cleanup_trial()
    try:
        return _run_training(spec, out, log, trial)
    finally:
        _cleanup_trial()


def _run_training(spec: ExperimentSpec, out: Path, log: logging.Logger, trial=None) -> dict:
    """
    Core training loop: build dataset/model/trainer, train for spec.runtime
    epochs, run the final measurement pass (final runs only), and return a metrics dict.

    The spec must already have plain (non-tunable-block) values — either
    normalised by normalize_optuna_attrs or resolved by suggest_from_cfg.

    When `trial` is provided (Optuna HPO mode) the *validation* accuracy is reported
    to Optuna after every epoch via trial.report() and trial.should_prune() is
    checked; a trial never evaluates the test set (FW3, D14).  If the pruner fires, a
    TrialPruned exception is raised *after* GPU memory is freed so subsequent trials
    are not starved of memory.
    """
    # ── Reproducibility ────────────────────────────────────────────────────
    seed = int(spec.runtime.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # ── Device ─────────────────────────────────────────────────────────────
    device_str = spec.runtime.get("device", "cuda")
    device = torch.device(
        device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    log.info("Using device: %s", device)

    # ── Dataset ────────────────────────────────────────────────────────────
    ds_cfg = dict(spec.dataset)
    dataset_name = ds_cfg.pop("name")
    batch_size   = batch_size_of(spec)
    ds_cfg.pop("batch_size", None)
    T            = ds_cfg.get("T", 25)

    if dataset_name not in LOADER_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Available: {sorted(LOADER_REGISTRY)}"
        )
    log.info("Loading dataset: %s (T=%d, batch=%d)", dataset_name, T, batch_size)
    ds_cfg["seed"] = seed
    ds_cfg.setdefault("pin_memory", False)
    train_loader, val_loader, test_loader = LOADER_REGISTRY[dataset_name](
        batch_size=batch_size,
        **{k: v for k, v in _strip_metadata(ds_cfg).items() if v is not None}
    )

    # ── Network ────────────────────────────────────────────────────────────
    m_cfg = dict(spec.model)
    model_name = m_cfg.pop("name")
    m_cfg.pop("algorithm_name", None)

    if model_name not in NETWORK_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {sorted(NETWORK_REGISTRY)}"
        )
    log.info("Building network: %s", model_name)
    network = NETWORK_REGISTRY[model_name](
        **{k: v for k, v in _strip_metadata(m_cfg).items() if v is not None}
    )
    network = network.to(device)

    # ── Trainer ────────────────────────────────────────────────────────────
    t_cfg = dict(spec.trainer)
    trainer_name = t_cfg.pop("name")

    if trainer_name not in TRAINER_REGISTRY:
        raise ValueError(
            f"Unknown trainer '{trainer_name}'. "
            f"Available: {sorted(TRAINER_REGISTRY.keys())}"
        )
    TrainerClass = TRAINER_REGISTRY[trainer_name]
    reason = neuron_problem(TrainerClass, getattr(network, "neuron", "lif"))
    if reason is not None:
        raise ValueError(f"{spec.name}: unsupported combination (N/S): {reason}")

    log.info("Building trainer: %s", trainer_name)
    trainer = TrainerClass(
        network=network,
        lr=t_cfg.pop("lr", 1e-3),
        batch_size=batch_size,
        seed=seed,
        **{k: v for k, v in _strip_metadata(t_cfg).items() if v is not None},
    )
    trainer = trainer.to(device)

    # ── Training loop ──────────────────────────────────────────────────────
    epochs   = int(spec.runtime.get("epochs", 10))
    progress = bool(spec.runtime.get("progress", False))
    epoch_metrics = []

    initial_firing_rate = measure_initial_firing_rate(network, train_loader, device)
    log.info("Initial firing rate per hidden layer: %s", initial_firing_rate)

    # ── LR schedule and epoch selection (FW9, D15, D16) ───────────────────
    lr_schedule = spec.runtime.get("lr_schedule", "cosine")
    if lr_schedule not in ("cosine", "constant"):
        raise ValueError(f"runtime.lr_schedule must be 'cosine' or 'constant', got {lr_schedule!r}")
    select_best = bool(spec.runtime.get("select_best_epoch", True))
    optimizers = [v for v in vars(trainer).values() if isinstance(v, torch.optim.Optimizer)]
    schedulers = []
    if lr_schedule == "cosine":
        if not optimizers:
            log.warning("lr_schedule=cosine: trainer %s has no torch optimizer, LR stays constant",
                        trainer_name)
        # One scheduler step per epoch, no warm-up: epoch e runs at lr0 (1 + cos(pi (e-1)/E)) / 2.
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs) for o in optimizers]
    weights_path = None if trial is not None else out / "best_weights.pt"
    best_val, best_epoch = -1.0, 0

    log.info("Training for %d epochs...", epochs)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        lr_now = optimizers[0].param_groups[0]["lr"] if optimizers else None
        train_metrics = train_one_epoch(trainer, train_loader, device, progress=progress)
        val_metrics   = evaluate(network, val_loader, device, progress=progress)
        val_acc       = val_metrics["accuracy"]
        for sch in schedulers:
            sch.step()
        if val_acc > best_val:  # strict: the first of equal epochs wins
            best_val, best_epoch = val_acc, epoch
            if select_best and weights_path is not None:
                _save_best(network, trainer, weights_path)

        epoch_metrics.append({
            "epoch":          epoch,
            "lr":             lr_now,
            "train_loss":     train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy":   val_acc,
            "train_time_s":   train_metrics["time_s"],
            "eval_time_s":    val_metrics["time_s"],
            "train_peak_memory_mb": train_metrics["peak_memory_mb"],
            "eval_peak_memory_mb":  val_metrics["peak_memory_mb"],
        })
        log.info(
            "Epoch %d/%d — lr: %s  loss: %.4f  train_acc: %.4f  val_acc: %.4f",
            epoch, epochs, lr_now,
            train_metrics["loss"], train_metrics["accuracy"], val_acc,
        )

        # ── Optuna pruning (HPO mode only) ───────────────────────────────
        if trial is not None:
            trial.report(val_acc, step=epoch)
            if trial.should_prune():
                import optuna as _op
                _pruned_exc = _op.TrialPruned()
                break
    else:
        _pruned_exc = None  # loop completed normally

    if not select_best and epoch_metrics:
        best_val, best_epoch = epoch_metrics[-1]["val_accuracy"], epochs  # last epoch reported
        if weights_path is not None and _pruned_exc is None:
            _save_best(network, trainer, weights_path)
    elif epoch_metrics and weights_path is not None and weights_path.is_file():
        network.load_state_dict(torch.load(weights_path, map_location=device))  # best-validation weights

    # The one test evaluation of a final run, on the reported (best-validation) weights (D16).
    final_test_acc = None
    if _pruned_exc is None and trial is None:
        test_metrics = evaluate(network, test_loader, device, progress=progress)
        final_test_acc = test_metrics["accuracy"]

    elapsed = time.time() - t0
    best_val_acc = max(best_val, 0.0)
    log.info(
        "Training done in %.1f s. Reported epoch %d, validation accuracy %.4f. Test accuracy: %s",
        elapsed, best_epoch, best_val_acc, "n/a" if final_test_acc is None else f"{final_test_acc:.4f}",
    )

    # ── Final measurement pass (R2.6) ─────────────────────────────────────
    # Training metrics and NeuroBench inference metrics of the selected network; skipped for HPO trials
    # (D14) and pruned runs. It works on copies and after the test number, so it cannot change the result;
    # a failure is recorded instead of losing the finished run.
    metrics_block = None
    if _pruned_exc is None and trial is None and spec.runtime.get("metrics", True):
        log.info("Running the final measurement pass...")
        try:
            metrics_block = run_metrics_pass(network, trainer, train_loader, test_loader, device, epoch_metrics)
        except Exception as e:
            log.warning("Measurement pass failed: %s", e)
            metrics_block = {"error": str(e)}

    update_count = trainer.update_count        # the trainer counts its own optimizer steps (FW8)
    update_schedule = trainer.update_schedule

    # Drop the heavy objects; _train_and_evaluate's cleanup step runs right after we return.
    del trainer, train_loader, val_loader, test_loader, network

    if _pruned_exc is not None:
        raise _pruned_exc

    return {
        "name":           spec.name,
        "trainer":        trainer_name,
        "model":          model_name,
        "dataset":        dataset_name,
        "test_accuracy":  final_test_acc,
        "val_accuracy":   best_val_acc,
        "best_epoch":     best_epoch,
        "best_weights_path": str(weights_path) if weights_path is not None and weights_path.is_file() else None,
        "train_loss":     epoch_metrics[-1]["train_loss"] if epoch_metrics else 0.0,
        "elapsed_s":      elapsed,
        "seed":           seed,
        "git_hash":       git_hash(),
        "update_count":   update_count,
        "update_schedule": update_schedule,
        "epochs":         epochs,
        "initial_firing_rate": initial_firing_rate,
        "epoch_metrics":  epoch_metrics,
        "machine":        {"hostname": platform.node(),
                           "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"},
        "metrics":        metrics_block,
    }


def _save_best_config(src: Path, dst: Path, spec: ExperimentSpec) -> None:
    """Copy the best trial's resolved config to the experiment root, keeping the Optuna block.

    The trial's own config has ``optuna: {}`` and its name; the root copy carries the experiment's
    name and the Optuna settings (the seed is runtime.seed), so the search can be reproduced. The best
    params are in ``optuna/best_params.yaml`` next to it.
    """
    import yaml

    with open(src) as f:
        (cfg,) = yaml.safe_load(f).values()
    cfg["name"] = spec.name
    cfg["opt"] = True
    cfg["optuna"] = dict(spec.optuna)
    with open(dst, "w") as f:
        yaml.dump({spec.name: cfg}, f, default_flow_style=False, sort_keys=False)


@contextlib.contextmanager
def _run_log(out: Path, level: int):
    """Give this run its own ``log.txt`` and take it away again when the run ends.

    The handler goes on the root logger, so it works whether or not the caller (the campaign
    runner) already configured logging. Nothing is left behind, so consecutive inline runs in
    one process do not share handlers or lines.
    """
    root = logging.getLogger()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handlers = [logging.FileHandler(out / "log.txt")]
    if not root.handlers:  # standalone `python experiment.py`: also print, as before
        handlers.append(logging.StreamHandler(sys.stdout))
    old_level = root.level
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
    try:
        yield
    finally:
        root.setLevel(old_level)
        for h in handlers:
            root.removeHandler(h)
            h.close()


def main(spec_path: str, output_dir: str) -> None:
    spec = ExperimentSpec.load(spec_path)
    out  = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    log_level = getattr(
        logging, spec.runtime.get("log_level", "INFO").upper(), logging.INFO
    )
    with _run_log(out, log_level):
        _main(spec, out)


def _final_runs(spec: ExperimentSpec, out: Path, log: logging.Logger) -> None:
    """Final run (FW10, D21): ``runtime.n_seeds`` seeds (0 .. N-1) of one config, each in ``out/seed_<s>/``
    with its own config.yaml, metrics.json and weights, then ``out/summary.json`` with mean and std
    (sample std, as results_figure) of every numeric per-run number. The summary is where the test
    number lives for an HPO-selected config; it is not named metrics.json, so results_figure reads the
    seed folders as the runs."""
    import statistics
    from dataclasses import replace

    n = int(spec.runtime["n_seeds"])
    if n < 1:
        raise ValueError(f"runtime.n_seeds must be >= 1, got {n}")
    runs = []
    for s in range(n):
        seed_dir = out / f"seed_{s}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_spec = replace(spec, runtime={**spec.runtime, "seed": s})
        metrics = _train_and_evaluate(seed_spec, seed_dir, log)
        save_experiment_config(seed_dir, seed_spec)
        save_experiment_metrics(seed_dir, metrics)
        runs.append(metrics)

    def numeric(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)

    stats = {}
    for k in runs[0]:
        if k != "seed" and all(numeric(r.get(k)) for r in runs):
            vals = [float(r[k]) for r in runs]
            stats[k] = {"mean": statistics.fmean(vals),
                        "std": statistics.stdev(vals) if n > 1 else None}
    summary = {"name": spec.name, "trainer": runs[0]["trainer"], "model": runs[0]["model"],
               "dataset": runs[0]["dataset"], "n_seeds": n, "seeds": list(range(n)),
               "folders": [f"seed_{s}" for s in range(n)], "metrics": stats}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info("Final run: %d seeds, results written to: %s", n, out)


def _main(spec: ExperimentSpec, out: Path) -> None:
    log = logging.getLogger(__name__)
    log.info("Starting experiment: %s", spec.name)

    # ── Normal run (opt=False) ──────────────────────────────────────────────
    if not spec.opt and spec.runtime.get("n_seeds") is not None:
        _final_runs(spec, out, log)
        return
    if not spec.opt:
        metrics = _train_and_evaluate(spec, out, log)
        save_experiment_config(out, spec)
        save_experiment_metrics(out, metrics)
        log.info("Results written to: %s", out)
        return

    # ── Optuna run (opt=True) ───────────────────────────────────────────────
    # Each trial resolves tunable blocks to concrete values, then trains.
    # All trials run in the same subprocess; GPU memory is freed between trials.
    from campaign.optuna_opt import default_params, run_study, suggest_from_cfg

    def objective(trial) -> float:
        trial_dir = out / "trials" / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        trial_spec = ExperimentSpec(
            name    = f"{spec.name}_t{trial.number}",
            opt     = False,
            trainer = suggest_from_cfg(spec.trainer, trial, "trainer"),
            model   = suggest_from_cfg(spec.model,   trial, "model"),
            dataset = suggest_from_cfg(spec.dataset,  trial, "dataset"),
            runtime = spec.runtime,
            optuna  = {},
        )

        metrics = _train_and_evaluate(trial_spec, trial_dir, log, trial=trial)
        save_experiment_config(trial_dir, trial_spec)
        save_experiment_metrics(trial_dir, metrics)

        return float(metrics["val_accuracy"])  # best validation accuracy over the trial's epochs

    seed = int(spec.runtime.get("seed", 42))
    optuna_cfg = {**spec.optuna, "seed": seed}

    study = run_study(
        spec_name  = spec.name,
        optuna_cfg = optuna_cfg,
        out_dir    = out,
        objective  = objective,
        defaults   = {
            **default_params(spec.trainer, "trainer"),
            **default_params(spec.model, "model"),
            **default_params(spec.dataset, "dataset"),
        },
    )

    # Save the best trial's config and metrics at the experiment root
    best_trial_dir = out / "trials" / f"trial_{study.best_trial.number:04d}"
    if (best_trial_dir / "metrics.json").exists():
        import shutil
        shutil.copy(best_trial_dir / "metrics.json", out / "metrics.json")
        _save_best_config(best_trial_dir / "config.yaml", out / "config.yaml", spec)

    log.info("Optuna study complete. Best trial: #%d", study.best_trial.number)
    log.info("Results written to: %s", out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 experiment.py <spec_json_path> <output_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
